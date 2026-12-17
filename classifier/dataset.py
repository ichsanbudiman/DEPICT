from __future__ import annotations

import json
import os

import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder
from torch_geometric.data import Data

from features import (
    EDGE_TYPES,
    FACTORY_DROP_RELS,
    KIND_BLOCK,
    LABEL_REMAP,
    NUM_EDGE_TYPES,
    TRAIN_LABELS,
    drop_relation_edges,
    edge_endpoints,
    node_id_safe,
    pad_kind_vector,
    parse_node,
    parse_rel_types,
    read_named_row,
    undirected_root_component,
    write_is_root,
)

FEATURES_FOLDER = "features"
DEFAULT_SUBGRAPH_FOLDER = "subgraph_pruned"


class GraphDataset:
    def __init__(
        self,
        base_dir: str,
        subgraph_folder: str = DEFAULT_SUBGRAPH_FOLDER,
        drop_uses_creates: bool = False,
    ):
        self.base_dir = base_dir
        self.subgraph_folder = subgraph_folder
        self.embedding_folder = FEATURES_FOLDER
        self.drop_uses_creates = bool(drop_uses_creates)
        self._warned_missing = set()
        if not os.path.isdir(base_dir):
            raise ValueError(f"Dataset base directory does not exist: {base_dir}")

        self.file_list = []
        self.labels = []
        self.project_mapping = {}
        projects = [
            d for d in os.listdir(base_dir)
            if os.path.isdir(os.path.join(base_dir, d)) and not d.startswith("._")
        ]
        if not projects:
            raise ValueError(f"No project directories found in {base_dir}")

        for project_dir in projects:
            subgraph_dir = os.path.join(base_dir, project_dir, subgraph_folder)
            if not os.path.isdir(subgraph_dir):
                continue
            for json_file in sorted(
                f for f in os.listdir(subgraph_dir)
                if f.endswith(".json") and not f.startswith("._")
            ):
                json_path = os.path.join(subgraph_dir, json_file)
                with open(json_path, encoding="utf-8") as f:
                    graph = json.load(f)
                raw = graph.get("label")
                raw_label = raw if raw is not None else "None"
                mapped = LABEL_REMAP.get(raw_label, raw_label)
                if mapped not in TRAIN_LABELS:
                    continue
                self.file_list.append(json_path)
                self.labels.append(mapped)
                self.project_mapping[len(self.file_list) - 1] = project_dir

        if not self.file_list:
            raise ValueError(
                f"No subgraphs loaded from {base_dir} / {subgraph_folder}"
            )
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(self.labels)

    def __len__(self):
        return len(self.file_list)

    def _feature_dir(self, project_dir: str, subgraph_stem: str) -> str:
        return os.path.join(
            self.base_dir, project_dir, self.embedding_folder, subgraph_stem,
        )

    def _index_map(self, feat_dir: str) -> dict[str, str]:
        path = os.path.join(feat_dir, "index.csv")
        mapping = {}
        if not os.path.isfile(path):
            return mapping
        import csv
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                nid = (row.get("node_id") or "").strip()
                rel = (row.get("csv_path") or "").strip()
                if nid and rel:
                    mapping[nid] = os.path.join(feat_dir, rel)
        return mapping

    def _load_kind_block(self, nid, kind, feat_dir, index_map):
        _off, _dim, names = KIND_BLOCK[kind]
        path = index_map.get(nid) or os.path.join(feat_dir, f"{node_id_safe(nid)}.csv")
        if not os.path.isfile(path):
            return np.zeros(len(names), dtype=np.float32), True
        try:
            return read_named_row(path, names), False
        except (ValueError, OSError, StopIteration, KeyError, TypeError):
            return np.zeros(len(names), dtype=np.float32), True

    def get(self, idx: int) -> Data:
        with open(self.file_list[idx], encoding="utf-8") as f:
            graph = json.load(f)
        raw_nodes = graph.get("nodes") or []
        edges = graph.get("edges") or []
        root_node = graph.get("root")
        if not raw_nodes:
            raise ValueError(f"Sample {idx}: 'nodes' must be a non-empty list")
        if root_node is None:
            raise ValueError(f"Sample {idx}: missing 'root' field")
        root_node = str(root_node)

        seen = set()
        node_ids = []
        kind_of = {}
        for raw in raw_nodes:
            nid, kind = parse_node(raw)
            if not nid or nid in seen:
                continue
            seen.add(nid)
            node_ids.append(nid)
            kind_of[nid] = kind

        valid_edges = []
        for edge in edges:
            src, dst = edge_endpoints(edge)
            if src is None or dst is None:
                continue
            rels = parse_rel_types(edge.get("relation_type", "unknown"))
            if not rels:
                continue
            if src in seen and dst in seen:
                valid_edges.append((src, dst, rels))

        if self.drop_uses_creates:
            valid_edges = drop_relation_edges(valid_edges, FACTORY_DROP_RELS)
        if root_node not in seen:
            raise ValueError(f"Sample {idx}: root '{root_node}' not found in nodes")

        root_component = undirected_root_component(node_ids, valid_edges, root_node)
        node_ids = [n for n in node_ids if n in root_component]
        kind_of = {n: kind_of[n] for n in node_ids}
        valid_edges = [
            e for e in valid_edges
            if e[0] in root_component and e[1] in root_component
        ]

        project_dir = self.project_mapping.get(idx)
        stem = os.path.splitext(os.path.basename(self.file_list[idx]))[0]
        feat_dir = self._feature_dir(project_dir, stem) if project_dir else ""
        index_map = self._index_map(feat_dir) if feat_dir else {}

        rows = []
        missing = 0
        missing_examples = []
        for nid in node_ids:
            kind = kind_of[nid]
            block, is_missing = self._load_kind_block(nid, kind, feat_dir, index_map)
            if is_missing:
                missing += 1
                if len(missing_examples) < 5:
                    missing_examples.append(nid)
            vec = pad_kind_vector(kind, block)
            write_is_root(vec, kind, 1.0 if nid == root_node else 0.0)
            rows.append(vec)
        if missing:
            warn_key = (project_dir, os.path.basename(self.file_list[idx]))
            if warn_key not in self._warned_missing:
                self._warned_missing.add(warn_key)
                ex = ", ".join(missing_examples)
                print(
                    f"[WARN] project={project_dir} subgraph={warn_key[1]} "
                    f"missing={missing}/{len(node_ids)} CSVs nodes=[{ex}]"
                )

        x = torch.tensor(np.vstack(rows), dtype=torch.float32)
        id_map = {nid: i for i, nid in enumerate(node_ids)}
        eidx, etype = [], []
        unknown = EDGE_TYPES["unknown"]
        for src, dst, rels in valid_edges:
            si, di = id_map[src], id_map[dst]
            for rel in rels:
                t = EDGE_TYPES.get(rel, unknown)
                eidx.append([si, di])
                etype.append(t)
                eidx.append([di, si])
                etype.append(t + NUM_EDGE_TYPES)
        if not eidx:
            for i in range(x.size(0)):
                eidx.append([i, i])
                etype.append(unknown)
        edge_index = torch.tensor(eidx, dtype=torch.long).t().contiguous()
        edge_type = torch.tensor(etype, dtype=torch.long)
        y = torch.tensor(
            self.label_encoder.transform([self.labels[idx]])[0], dtype=torch.long,
        )
        # Do not name this *index*: PyG treats that as an edge offset.
        gold_root = torch.tensor([id_map[root_node]], dtype=torch.long)
        return Data(
            x=x,
            edge_index=edge_index,
            edge_type=edge_type,
            y=y,
            gold_root=gold_root,
        )

    def __getitem__(self, idx):
        return self.get(int(idx))
