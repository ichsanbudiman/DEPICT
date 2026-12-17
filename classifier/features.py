from __future__ import annotations

import csv
import hashlib
import json
import os

import numpy as np

TYPE_FEAT_NAMES = [
    "is_interface",
    "is_abstract",
    "is_final",
    "is_public",
    "n_fields_total",
    "n_fields_static",
    "n_methods_total",
    "n_methods_public",
    "n_ctors_total",
    "has_private_ctor",
    "n_direct_supertypes",
    "n_direct_subtypes",
    "fan_in_calls",
    "fan_out_calls",
    "is_root",
    "hop_distance",
    "has_bidirectional_call",
]
METHOD_FEAT_NAMES = [
    "method_visibility_public",
    "method_visibility_protected",
    "method_visibility_private",
    "is_abstract",
    "is_constructor",
    "n_params",
    "return_kind_void",
    "return_kind_self",
    "return_kind_super",
    "return_kind_interface",
    "return_kind_other",
    "overrides_base_method",
    "calls_sibling_that_creates",
    "forwarding_ratio",
    "calls_on_held_field",
    "total_calls",
    "allocates_types_count",
    "allocates_self_type",
    "allocates_subtype_of_return",
    "loops_over_collection_and_calls_iface",
    "synchronization_used",
    "has_dispatch_to_caller",
    "calls_method_using_owner",
    "is_root",
    "hop_distance",
    "has_bidirectional_call",
]
FIELD_FEAT_NAMES = [
    "field_visibility_public",
    "field_visibility_private",
    "field_visibility_protected",
    "field_visibility_package",
    "field_is_static",
    "field_is_final",
    "field_is_volatile",
    "field_is_transient",
    "field_type_primitive",
    "field_type_generic",
    "type_relation_self",
    "type_relation_super",
    "type_relation_interface_of_owner",
    "type_relation_unrelated",
    "field_initialized",
    "field_initialized_literal",
    "field_initialized_new",
    "is_collection",
    "has_project_element_type",
    "is_root",
    "hop_distance",
    "has_bidirectional_call",
]

KIND_NAMES = ("type", "method", "field")
KIND_TO_IDX = {"type": 0, "method": 1, "field": 2}
KIND_DIM = len(KIND_NAMES)
TYPE_DIM = len(TYPE_FEAT_NAMES)
METHOD_DIM = len(METHOD_FEAT_NAMES)
FIELD_DIM = len(FIELD_FEAT_NAMES)
TYPE_OFF = KIND_DIM
METHOD_OFF = TYPE_OFF + TYPE_DIM
FIELD_OFF = METHOD_OFF + METHOD_DIM
NODE_INPUT_DIM = FIELD_OFF + FIELD_DIM  # 68

KIND_BLOCK = {
    "type": (TYPE_OFF, TYPE_DIM, TYPE_FEAT_NAMES),
    "method": (METHOD_OFF, METHOD_DIM, METHOD_FEAT_NAMES),
    "field": (FIELD_OFF, FIELD_DIM, FIELD_FEAT_NAMES),
}

_TYPE_COUNT = (
    "n_fields_total",
    "n_fields_static",
    "n_methods_total",
    "n_methods_public",
    "n_ctors_total",
    "n_direct_supertypes",
    "n_direct_subtypes",
    "fan_in_calls",
    "fan_out_calls",
)
_METHOD_COUNT = ("n_params", "total_calls", "allocates_types_count")
COUNT_FEATURE_INDICES = tuple(
    [TYPE_OFF + TYPE_FEAT_NAMES.index(n) for n in _TYPE_COUNT]
    + [METHOD_OFF + METHOD_FEAT_NAMES.index(n) for n in _METHOD_COUNT]
)

_STRUCT_TAIL = 3
FREEZE_INDICES = tuple(
    list(range(KIND_DIM))
    + [TYPE_OFF + TYPE_DIM - i for i in range(_STRUCT_TAIL, 0, -1)]
    + [METHOD_OFF + METHOD_DIM - i for i in range(_STRUCT_TAIL, 0, -1)]
    + [FIELD_OFF + FIELD_DIM - i for i in range(_STRUCT_TAIL, 0, -1)]
)

EDGE_TYPES = {
    "has_method": 0,
    "has_constructor": 1,
    "has_field": 2,
    "inherits": 3,
    "implements": 4,
    "has": 5,
    "has_element": 6,
    "uses": 7,
    "uses_element": 8,
    "references": 9,
    "creates": 10,
    "calls": 11,
    "delegates": 12,
    "delegates_via_field": 13,
    "overrides": 14,
    "implements_method": 15,
    "reads_field": 16,
    "writes_field": 17,
    "unknown": 18,
}
NUM_EDGE_TYPES = len(EDGE_TYPES)
TOTAL_EDGE_TYPES = NUM_EDGE_TYPES * 2

FACTORY_DROP_RELS = frozenset({"uses", "creates"})

_CSV_HEADER_ALIASES = {
    "calls_sibling_that_creates": "calls_factory_method_in_same_class",
    "calls_on_held_field": "calls_on_held_adaptee_ratio",
    "calls_method_using_owner": "has_builder_step_calls",
}

LABEL_REMAP = {
    "AbstractFactory": "Factory",
    "FactoryMethod": "Factory",
}
TRAIN_LABELS = {"Factory", "Adapter", "Visitor", "Observer", "Facade", "None"}


def node_id_safe(nid: str) -> str:
    s = nid.replace(":", "_").replace("/", "_").replace("\\", "_").replace(" ", "_")
    if len(s) > 180:
        s = s[:140] + "_" + hashlib.sha1(nid.encode()).hexdigest()[:10]
    return s


def parse_node(raw) -> tuple[str, str]:
    if isinstance(raw, dict):
        nid = str(raw.get("id") or "")
        kind = str(raw.get("kind") or "type").strip().lower()
        if kind not in KIND_TO_IDX:
            kind = "type"
        return nid, kind
    return str(raw), "type"


def parse_rel_types(rel) -> list[str]:
    if isinstance(rel, list):
        return [str(r) for r in rel if r]
    if isinstance(rel, str):
        text = rel.strip()
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return [str(r) for r in parsed if r]
            except (json.JSONDecodeError, ValueError):
                pass
        return [text] if text else []
    return [str(rel)] if rel else []


def edge_endpoints(edge: dict) -> tuple[str | None, str | None]:
    src = edge.get("src_id", edge.get("src_class_id"))
    dst = edge.get("dst_id", edge.get("dst_class_id"))
    if src is None or dst is None:
        return None, None
    return str(src), str(dst)


def pad_kind_vector(kind: str, block: np.ndarray) -> np.ndarray:
    x = np.zeros(NODE_INPUT_DIM, dtype=np.float32)
    x[KIND_TO_IDX.get(kind, 0)] = 1.0
    off, dim, _ = KIND_BLOCK[kind if kind in KIND_BLOCK else "type"]
    vec = np.asarray(block, dtype=np.float32).reshape(-1)
    if vec.size != dim:
        raise ValueError(f"{kind} block dim {vec.size} != {dim}")
    x[off:off + dim] = vec
    return x


def write_is_root(x: np.ndarray, kind: str, is_root: float) -> None:
    off, _dim, names = KIND_BLOCK[kind if kind in KIND_BLOCK else "type"]
    x[off + names.index("is_root")] = is_root


def drop_relation_edges(valid_edges, dropped: frozenset[str]):
    """Strip relation names. An edge with none left is removed.

    Other names on the same pair stay, so a method that both creates a type
    and calls it keeps the call.
    """
    if not dropped:
        return valid_edges
    kept = []
    for src, dst, rels in valid_edges:
        remain = [rel for rel in rels if rel not in dropped]
        if remain:
            kept.append((src, dst, remain))
    return kept


def undirected_root_component(node_ids, valid_edges, root: str) -> set[str]:
    """Nodes that can still reach the root after a relation drop."""
    adjacency = {n: set() for n in node_ids}
    present = set(node_ids)
    for src, dst, _ in valid_edges:
        if src in present and dst in present:
            adjacency[src].add(dst)
            adjacency[dst].add(src)
    component = {root}
    queue = [root]
    while queue:
        cur = queue.pop(0)
        for nb in adjacency.get(cur, ()):
            if nb not in component:
                component.add(nb)
                queue.append(nb)
    return component


def _csv_cell(row: dict, name: str):
    if name in row and row[name] not in (None, ""):
        return row[name]
    old = _CSV_HEADER_ALIASES.get(name)
    if old and old in row and row[old] not in (None, ""):
        return row[old]
    return None


def read_named_row(path: str, names: list[str]) -> np.ndarray:
    with open(path, newline="", encoding="utf-8") as f:
        row = next(csv.DictReader(f), None)
    if row is None:
        raise ValueError(f"empty feature CSV: {path}")
    out = np.zeros(len(names), dtype=np.float32)
    for i, name in enumerate(names):
        cell = _csv_cell(row, name)
        if cell is None:
            continue
        out[i] = float(cell)
    return out


def _freeze_mask() -> np.ndarray:
    mask = np.zeros(NODE_INPUT_DIM, dtype=bool)
    mask[list(FREEZE_INDICES)] = True
    return mask


def _kind_row_index(x: np.ndarray):
    scores = x[:, :KIND_DIM]
    present = scores.max(axis=1) > 0
    return present, np.argmax(scores, axis=1)


def _active_columns_for_kind(kind: str) -> np.ndarray:
    off, dim, _ = KIND_BLOCK[kind]
    freeze = _freeze_mask()
    return np.array(
        [i for i in range(off, off + dim) if not freeze[i]],
        dtype=np.int64,
    )


class FeatureNormalizer:
    """log1p on counts, then a z-score fit on that kind's training nodes only.

    Kind one-hot, ``is_root``, hop distance, and the bidirectional-call flag
    stay as stored. An inactive kind slice stays 0.
    """

    def __init__(self):
        self.fitted = False
        self.mean_ = None
        self.std_ = None
        self._freeze = _freeze_mask()
        self._active = ~self._freeze

    def _log1p_counts(self, x: np.ndarray) -> np.ndarray:
        x = x.copy()
        cols = list(COUNT_FEATURE_INDICES)
        x[:, cols] = np.log1p(np.clip(x[:, cols], 0, None))
        return x

    def fit(self, rows: list[np.ndarray]) -> None:
        all_x = np.vstack(rows)
        if all_x.shape[1] != NODE_INPUT_DIM:
            raise ValueError(f"node dim {all_x.shape[1]} != {NODE_INPUT_DIM}")
        work = self._log1p_counts(all_x)
        present, kind_idx = _kind_row_index(all_x)
        active_cols = np.flatnonzero(self._active)
        mean = np.zeros(active_cols.size, dtype=np.float32)
        std = np.ones(active_cols.size, dtype=np.float32)
        for name, ki in KIND_TO_IDX.items():
            kind_cols = _active_columns_for_kind(name)
            if kind_cols.size == 0:
                continue
            loc = np.searchsorted(active_cols, kind_cols)
            selected = np.flatnonzero(present & (kind_idx == ki))
            if selected.size == 0:
                continue
            block = work[np.ix_(selected, kind_cols)]
            mean[loc] = block.mean(axis=0)
            std[loc] = np.maximum(block.std(axis=0), 1e-6)
        self.mean_ = mean
        self.std_ = std
        self.fitted = True

    def transform(self, x_np: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("FeatureNormalizer.fit() must be called first")
        out = self._log1p_counts(np.asarray(x_np, dtype=np.float32))
        present, kind_idx = _kind_row_index(out)
        active_cols = np.flatnonzero(self._active)
        for name, ki in KIND_TO_IDX.items():
            kind_cols = _active_columns_for_kind(name)
            if kind_cols.size == 0:
                continue
            loc = np.searchsorted(active_cols, kind_cols)
            selected = np.flatnonzero(present & (kind_idx == ki))
            if selected.size == 0:
                continue
            block = out[np.ix_(selected, kind_cols)]
            block = (block - self.mean_[loc]) / (self.std_[loc] + 1e-8)
            out[np.ix_(selected, kind_cols)] = block
        return out

    def save(self, path: str) -> None:
        np.savez(
            path,
            mean=self.mean_,
            std=self.std_,
            count_indices=np.array(COUNT_FEATURE_INDICES),
            freeze_indices=np.array(FREEZE_INDICES),
        )


def load_graph_tsv_keys(tsv_path: str) -> list[tuple[str, str]]:
    keys = []
    with open(tsv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            folder = (row.get("folder") or "").strip()
            stem = (row.get("stem") or "").strip()
            if folder and stem:
                keys.append((folder, stem))
    return keys


def assign_from_graph_tsvs(dataset, train_keys, eval_keys, fold_label: str):
    key_to_idx = {}
    for inst_idx, proj in dataset.project_mapping.items():
        stem = os.path.splitext(os.path.basename(dataset.file_list[inst_idx]))[0]
        key_to_idx[(proj, stem)] = inst_idx

    train_set = set(train_keys)
    eval_set = set(eval_keys)
    overlap = train_set & eval_set
    if overlap:
        print(
            f"  [{fold_label}] Warning: {len(overlap)} graphs in both TSVs; "
            "assigning to eval"
        )
        train_set -= overlap

    train_list, eval_list = [], []
    missing_train = missing_eval = 0
    for key in train_set:
        idx = key_to_idx.get(key)
        if idx is None:
            missing_train += 1
            continue
        train_list.append(idx)
    for key in eval_set:
        idx = key_to_idx.get(key)
        if idx is None:
            missing_eval += 1
            continue
        eval_list.append(idx)

    if missing_train or missing_eval:
        print(
            f"  [{fold_label}] TSV keys missing from loaded graphs: "
            f"train={missing_train} eval={missing_eval}"
        )
    if not train_list:
        raise ValueError(f"[{fold_label}] train_graphs.tsv matched 0 graphs")
    if not eval_list:
        raise ValueError(f"[{fold_label}] eval_graphs.tsv matched 0 graphs")
    return np.array(sorted(train_list)), np.array(sorted(eval_list))
