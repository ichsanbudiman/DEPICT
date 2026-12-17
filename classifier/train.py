from __future__ import annotations

import copy
import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
)
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

from features import NODE_INPUT_DIM, NUM_EDGE_TYPES, FeatureNormalizer, assign_from_graph_tsvs, load_graph_tsv_keys
from model import Classifier, set_pending_root
from split import assign_inner_instance_val, assign_inner_project_val

SUFFIX = "gine_linear_cross_project"


def class_weight_vector(y, n_classes: int, weighted: bool) -> np.ndarray:
    counts = np.bincount(np.asarray(y, dtype=int), minlength=n_classes)
    present = counts > 0
    weights = np.ones(n_classes, dtype=np.float32)
    if weighted and int(present.sum()) > 0:
        total = int(len(y))
        weights[:] = 0.0
        weights[present] = total / (int(present.sum()) * counts[present])
        mean_w = float(weights[present].mean())
        if mean_w > 0:
            weights[present] /= mean_w
    return weights


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)
    if os.environ.get("DETERMINISTIC_CUDNN", "0").strip().lower() in ("1", "true", "yes"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    elif torch.cuda.is_available() and os.environ.get("CUDNN_BENCHMARK", "1").strip().lower() in (
        "1", "true", "yes",
    ):
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available() and os.environ.get("ENABLE_TF32", "1").strip().lower() in (
        "1", "true", "yes",
    ):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass


def _worker_init_fn(_):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def _to_device(batch, device):
    if torch.cuda.is_available() and getattr(device, "type", None) == "cuda":
        batch = batch.to(device, non_blocking=True)
    else:
        batch = batch.to(device)
    root = getattr(batch, "gold_root", None)
    if root is not None and torch.is_tensor(root) and root.dim() == 0:
        root = root.view(1)
    set_pending_root(root)
    return batch


def _loader_kwargs():
    cuda = torch.cuda.is_available()
    try:
        nw = int(os.environ.get("DATA_NUM_WORKERS", "0" if not cuda else "4"))
    except ValueError:
        nw = 0
    if not cuda:
        nw = 0
    kwargs = dict(
        num_workers=nw,
        pin_memory=cuda,
        persistent_workers=nw > 0,
        worker_init_fn=_worker_init_fn if nw > 0 else None,
    )
    if nw > 0:
        try:
            kwargs["prefetch_factor"] = int(os.environ.get("DATA_PREFETCH_FACTOR", "2"))
        except ValueError:
            kwargs["prefetch_factor"] = 2
    return kwargs


def _amp_setup(enabled: bool):
    if not (enabled and torch.cuda.is_available()):
        return None, None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, None
    return torch.float16, torch.amp.GradScaler("cuda", enabled=True)


def _per_class(y_true, y_pred, class_names):
    n = len(class_names)
    labels = list(range(n))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    rows = {}
    gmeans = []
    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        tn = int(cm.sum() - (tp + fp + fn))
        spec = float(tn / (tn + fp)) if (tn + fp) else 0.0
        rec = float(recall[i])
        gmean = float(np.sqrt(rec * spec)) if (rec > 0 and spec > 0) else 0.0
        gmeans.append(gmean)
        rows[f"precision_{name}"] = float(precision[i])
        rows[f"recall_{name}"] = rec
        rows[f"f1_{name}"] = float(f1[i])
        rows[f"specificity_{name}"] = spec
        rows[f"gmean_{name}"] = gmean
        rows[f"n_{name}"] = int((np.asarray(y_true) == i).sum())
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(np.mean(f1)),
        "gmean_macro": float(np.mean(gmeans)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.0,
        "confusion_matrix": cm.tolist(),
        **rows,
    }


def _predict(model, loader, normalizer, device, amp_dtype):
    model.eval()
    ys, preds = [], []
    with torch.no_grad():
        for batch in loader:
            batch = _to_device(batch, device)
            x = torch.tensor(
                normalizer.transform(batch.x.detach().cpu().numpy()),
                dtype=torch.float32,
                device=device,
            )
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(x, batch.edge_index, batch.edge_type, batch.batch)
            else:
                logits = model(x, batch.edge_index, batch.edge_type, batch.batch)
            ys.append(batch.y.detach().cpu().numpy())
            preds.append(logits.argmax(dim=1).detach().cpu().numpy())
    return np.concatenate(ys), np.concatenate(preds)


def _inner_split(dataset, labels, train_idx, n_classes, seed, fold, val_frac, graph_cap):
    inner_seed = int(seed) + fold * 1000
    projects = np.array(sorted({dataset.project_mapping[int(i)] for i in train_idx}))
    proj_labels, proj_counts = [], []
    for proj in projects:
        members = [i for i in train_idx if dataset.project_mapping[int(i)] == proj]
        proj_counts.append(len(members))
        counts = np.bincount(labels[members], minlength=n_classes)
        proj_labels.append(int(counts.argmax()))
    tr_p, va_p = assign_inner_project_val(
        projects,
        np.asarray(proj_labels, dtype=int),
        np.asarray(proj_counts, dtype=int),
        val_frac=val_frac,
        graph_cap=graph_cap,
        random_state=inner_seed,
    )
    train_projects = set(projects[tr_p])
    val_projects = set(projects[va_p])
    train_inner = np.array(
        [i for i in train_idx if dataset.project_mapping[int(i)] in train_projects],
        dtype=int,
    )
    val_inner = np.array(
        [i for i in train_idx if dataset.project_mapping[int(i)] in val_projects],
        dtype=int,
    )
    if val_inner.size == 0:
        min_val = 0
    else:
        val_counts = np.bincount(labels[val_inner], minlength=n_classes)
        min_val = int(val_counts.min()) if val_counts.size else 0
    if min_val < 2:
        print(
            f"  [WARN] Project-level val split has classes with "
            f"<2 val instances (min={min_val}). "
            f"Falling back to instance-level inner split ({val_frac:.0%} of graphs)."
        )
        temp_train, temp_val = assign_inner_instance_val(
            labels[train_idx], val_frac=val_frac, random_state=inner_seed,
        )
        train_inner = train_idx[temp_train]
        val_inner = train_idx[temp_val]
    else:
        print(
            f"  Val projects (inner) : {len(val_projects)} projects / "
            f"{len(val_inner)} graphs"
        )
    return train_inner, val_inner


def run(config: dict) -> None:
    from dataset import GraphDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(int(config["seed"]))
    logs_dir = config["logs_dir"]
    os.makedirs(logs_dir, exist_ok=True)
    dataset = GraphDataset(
        config["dataset_path"],
        subgraph_folder=config["subgraph_folder"],
        drop_uses_creates=config["drop_uses_creates"],
    )
    labels = np.asarray(dataset.label_encoder.transform(dataset.labels), dtype=int)
    class_names = [str(c) for c in dataset.label_encoder.classes_]
    n_classes = len(class_names)
    print(f"  Graphs loaded : {len(dataset)}")
    print(f"  Classes       : {class_names}")
    print(f"  Device        : {device}")

    splits_dir = config["splits_dir"]
    fold_dirs = sorted(
        d for d in os.listdir(splits_dir)
        if d.startswith("fold_") and os.path.isdir(os.path.join(splits_dir, d))
    )
    if not fold_dirs:
        raise FileNotFoundError(f"No fold_XX directories in {splits_dir}")

    amp_dtype, scaler = _amp_setup(True)
    loader_kwargs = _loader_kwargs()
    all_metrics = []
    all_graphs = []
    start_fold = int(config["start_fold"])
    end_fold = config.get("end_fold")

    for fold, fold_dir in enumerate(fold_dirs, start=1):
        if fold < start_fold:
            continue
        if end_fold is not None and fold > int(end_fold):
            break
        fold_path = os.path.join(splits_dir, fold_dir)
        train_idx, test_idx = assign_from_graph_tsvs(
            dataset,
            load_graph_tsv_keys(os.path.join(fold_path, "train_graphs.tsv")),
            load_graph_tsv_keys(os.path.join(fold_path, "eval_graphs.tsv")),
            fold_dir,
        )
        print(f"\n{'=' * 55}")
        print(f"  Fold {fold}/{len(fold_dirs)}")
        print(f"{'=' * 55}")
        train_inner, val_inner = _inner_split(
            dataset, labels, train_idx, n_classes,
            config["seed"], fold, config["inner_val_frac"], config["inner_val_graph_cap"],
        )
        print(
            f"  Train: {len(train_inner)} | Val: {len(val_inner)} | "
            f"Test: {len(test_idx)}"
        )

        normalizer = FeatureNormalizer()
        rows = [dataset.get(int(i)).x.numpy() for i in train_inner]
        normalizer.fit(rows)
        normalizer.save(os.path.join(logs_dir, f"{SUFFIX}_fold{fold}_normalizer.npz"))

        weights = class_weight_vector(
            labels[train_inner], n_classes, config["class_weighted"],
        )
        class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
        if config["class_weighted"]:
            print("  Class weights : on (inverse frequency, mean 1, inner train only)")
        else:
            print("  Class weights : off (uniform 1, plain cross-entropy)")

        train_loader = DataLoader(
            Subset(dataset, train_inner.tolist()),
            batch_size=config["batch_size"],
            shuffle=True,
            **loader_kwargs,
        )
        val_loader = DataLoader(
            Subset(dataset, val_inner.tolist()),
            batch_size=config["batch_size"],
            shuffle=False,
            **loader_kwargs,
        )
        test_loader = DataLoader(
            Subset(dataset, test_idx.tolist()),
            batch_size=config["batch_size"],
            shuffle=False,
            **loader_kwargs,
        )

        model = Classifier(
            in_dim=NODE_INPUT_DIM,
            hidden_dim=config["hidden_dim"],
            num_classes=n_classes,
            num_relations=NUM_EDGE_TYPES,
            edge_dim=config["edge_dim"],
            dropout=config["dropout"],
            edge_drop=config["edge_drop"],
            use_edge_features=config["edge_features"],
            zero_node=config["zero_node"],
            zero_edge_type_ids=config["zero_edge_type_ids"],
        ).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config["learning_rate"],
            weight_decay=config["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5,
            patience=config["lr_patience"], min_lr=1e-6,
        )
        last_state = copy.deepcopy(model.state_dict())
        best_score = float("inf")
        patience_ctr = 0
        accum = int(config["accumulation_steps"])
        stopped = config["max_epochs"]

        for epoch in range(1, config["max_epochs"] + 1):
            model.train()
            total_loss = 0.0
            micro = 0
            optimizer.zero_grad(set_to_none=True)
            for batch in train_loader:
                batch = _to_device(batch, device)
                x = torch.tensor(
                    normalizer.transform(batch.x.detach().cpu().numpy()),
                    dtype=torch.float32,
                    device=device,
                )
                if amp_dtype is not None:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        logits = model(x, batch.edge_index, batch.edge_type, batch.batch)
                        loss = F.cross_entropy(logits, batch.y, weight=class_weights)
                else:
                    logits = model(x, batch.edge_index, batch.edge_type, batch.batch)
                    loss = F.cross_entropy(logits, batch.y, weight=class_weights)
                loss_scaled = loss / accum
                if scaler is not None:
                    scaler.scale(loss_scaled).backward()
                else:
                    loss_scaled.backward()
                micro += 1
                if micro % accum == 0:
                    if scaler is not None:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                total_loss += float(loss.item())
            if micro % accum != 0:
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            avg_train = total_loss / max(len(train_loader), 1)

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    batch = _to_device(batch, device)
                    x = torch.tensor(
                        normalizer.transform(batch.x.detach().cpu().numpy()),
                        dtype=torch.float32,
                        device=device,
                    )
                    if amp_dtype is not None:
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            logits = model(x, batch.edge_index, batch.edge_type, batch.batch)
                            val_loss += float(
                                F.cross_entropy(logits, batch.y, weight=class_weights).item()
                            )
                    else:
                        logits = model(x, batch.edge_index, batch.edge_type, batch.batch)
                        val_loss += float(
                            F.cross_entropy(logits, batch.y, weight=class_weights).item()
                        )
            avg_val = val_loss / max(len(val_loader), 1)
            scheduler.step(avg_val)
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"  Epoch {epoch:3d} | Train: {avg_train:.4f} | "
                f"Val: {avg_val:.4f} | LR: {lr:.2e}"
            )
            if avg_val < best_score:
                best_score = avg_val
                patience_ctr = 0
            else:
                patience_ctr += 1
                if patience_ctr >= config["early_stop_patience"]:
                    stopped = epoch
                    print(f"  Early stopping at epoch {epoch}")
                    break
            last_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(last_state)
        torch.save(last_state, os.path.join(logs_dir, f"{SUFFIX}_fold{fold}_model.pt"))
        y_true, y_pred = _predict(model, test_loader, normalizer, device, amp_dtype)
        metrics = _per_class(y_true, y_pred, class_names)
        metrics["fold"] = fold
        metrics["stopped_epoch"] = int(stopped)
        all_metrics.append(metrics)
        true_names = dataset.label_encoder.inverse_transform(y_true)
        pred_names = dataset.label_encoder.inverse_transform(y_pred)
        graph_pred = pd.DataFrame({
            "fold": fold,
            "folder": [dataset.project_mapping.get(int(i), "") for i in test_idx],
            "stem": [
                os.path.splitext(os.path.basename(dataset.file_list[int(i)]))[0]
                for i in test_idx
            ],
            "true_label": true_names,
            "predicted_label": pred_names,
            "correct": y_true == y_pred,
        })
        all_graphs.append(graph_pred)
        rows_out = []
        for row in all_metrics:
            flat = {k: v for k, v in row.items() if k != "confusion_matrix"}
            flat["confusion_matrix"] = json.dumps(row["confusion_matrix"])
            rows_out.append(flat)
        pd.DataFrame(rows_out).to_csv(
            os.path.join(logs_dir, f"{SUFFIX}_metrics.csv"),
            index=False,
        )
        pd.concat(all_graphs, ignore_index=True).to_csv(
            os.path.join(logs_dir, f"{SUFFIX}_graph_predictions.csv"),
            index=False,
        )
        print(
            f"  Fold {fold} acc {metrics['accuracy']:.4f}  "
            f"macro-F1 {metrics['f1_macro']:.4f}  "
            f"macro G {metrics['gmean_macro']:.4f}"
        )

    if not all_metrics:
        return
    cms = [np.asarray(m["confusion_matrix"], dtype=np.int64) for m in all_metrics]
    pooled = sum(cms)
    print(f"\n  Pooled eval ({int(pooled.sum())} graphs)")
    print(f"  {'pattern':<14} {'precision':>10} {'recall':>8} {'f1':>8} {'n':>6}")
    f1s = []
    for i, name in enumerate(class_names):
        tp = pooled[i, i]
        fp = pooled[:, i].sum() - tp
        fn = pooled[i, :].sum() - tp
        support = int(pooled[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1s.append(f1)
        print(f"  {name:<14} {prec:10.4f} {rec:8.4f} {f1:8.4f} {support:6d}")
    acc = float(np.trace(pooled) / pooled.sum()) if pooled.sum() else 0.0
    print(f"  pooled acc     : {acc:.4f}")
    print(f"  pooled macro-F1: {float(np.mean(f1s)):.4f}")
    print(f"  correct        : {int(np.trace(pooled))}/{int(pooled.sum())}")
