from __future__ import annotations

import os
import sys


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def resolve_dataset(path: str) -> tuple[str, str]:
    path = os.path.abspath(path)
    nested = os.path.join(path, "dataset")
    if os.path.isdir(nested):
        return nested, path
    parent = os.path.dirname(path)
    if os.path.basename(path) == "dataset" and os.path.isdir(os.path.join(parent, "folds")):
        return path, parent
    return path, parent


def main() -> None:
    dataset_in = os.environ.get("DATASET_PATH", "").strip()
    if not dataset_in:
        raise SystemExit("DATASET_PATH is required")
    graphs_root, v5_root = resolve_dataset(dataset_in)
    splits = os.environ.get("SPLITS_DIR", "").strip()
    if not splits:
        splits = os.path.join(v5_root, "folds", "lpo_10fold")
    if not os.path.isdir(splits):
        raise SystemExit(f"SPLITS_DIR not found: {splits}")

    logs_dir = os.environ.get("GNN_LOGS_DIR", "").strip()
    if not logs_dir:
        raise SystemExit("GNN_LOGS_DIR is required")
    end_raw = os.environ.get("TRAIN_END_FOLD", "").strip()

    print("=" * 60)
    print("  protocol       : LPO-10")
    print("  x_v            : on")
    print("  e_uv           : ZERO")
    print("  residual       : off")
    print("  class weights  : on")
    print("  checkpoint     : last")
    print(f"  seed           : {_int('SEED', 42)}")
    print(f"  splits         : {splits}")
    print(f"  graphs         : {graphs_root}")
    print("=" * 60)

    from train import run

    run({
        "dataset_path": graphs_root,
        "splits_dir": splits,
        "logs_dir": logs_dir,
        "subgraph_folder": os.environ.get("SUBGRAPH_FOLDER", "subgraph_pruned"),
        "seed": _int("SEED", 42),
        "start_fold": _int("TRAIN_START_FOLD", 1),
        "end_fold": int(end_raw) if end_raw else None,
        "batch_size": _int("BATCH_SIZE", 8),
        "accumulation_steps": _int("ACCUMULATION_STEPS", 2),
        "max_epochs": _int("MAX_EPOCHS", 300),
        "learning_rate": _float("LR", 1e-3),
        "weight_decay": _float("WEIGHT_DECAY", 1e-3),
        "dropout": _float("DROPOUT", 0.6),
        "edge_drop": _float("EDGE_DROP", 0.2),
        "hidden_dim": _int("HIDDEN_DIM", 128),
        "edge_dim": _int("EDGE_DIM", 32),
        "early_stop_patience": _int("EARLY_STOP_PATIENCE", 40),
        "lr_patience": _int("LR_PATIENCE", 20),
        "inner_val_frac": _float("INNER_VAL_FRAC", 0.10),
        "inner_val_graph_cap": _float("INNER_VAL_GRAPH_CAP", 0.15),
        "edge_features": True,
        "zero_node": False,
        "zero_edge_type_ids": [],
        "drop_uses_creates": False,
        "class_weighted": True,
    })


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(0)
