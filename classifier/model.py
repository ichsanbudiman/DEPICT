from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv
from torch_geometric.nn.aggr import AttentionalAggregation
from torch_geometric.utils import dropout_edge

ZERO_VECTOR_NOISE_SCALE = 0.02
_PENDING_ROOT = {"index": None}


def set_pending_root(index) -> None:
    _PENDING_ROOT["index"] = index


def global_root_index(batch_vec: torch.Tensor, local_root: torch.Tensor) -> torch.Tensor:
    local_root = local_root.reshape(-1).to(dtype=torch.long, device=batch_vec.device)
    n_graphs = int(batch_vec.max().item()) + 1 if batch_vec.numel() else 0
    if local_root.numel() != n_graphs:
        raise RuntimeError(
            f"root_index length {local_root.numel()} != num graphs {n_graphs}"
        )
    counts = torch.bincount(batch_vec, minlength=n_graphs)
    ptr = torch.zeros(n_graphs, device=batch_vec.device, dtype=torch.long)
    if n_graphs > 1:
        ptr[1:] = torch.cumsum(counts[:-1], dim=0)
    return ptr + local_root


def zero_selected_edge_rows(edge_attr, edge_type, type_ids):
    if type_ids is None or type_ids.numel() == 0:
        return edge_attr
    mask = torch.isin(edge_type, type_ids)
    if not bool(mask.any()):
        return edge_attr
    out = edge_attr.clone()
    out[mask] = 0
    return out


class GINEBlock(nn.Module):
    def __init__(self, dim: int, edge_dim: int, p_drop: float):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.conv = GINEConv(mlp, edge_dim=edge_dim, eps=0.0, train_eps=False)
        self.drop = nn.Dropout(p_drop)

    def forward(self, x, edge_index, edge_attr):
        h = self.conv(self.norm(x), edge_index, edge_attr)
        h = self.drop(F.gelu(h))
        return h + x


class Classifier(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_relations: int,
        edge_dim: int = 32,
        dropout: float = 0.6,
        edge_drop: float = 0.2,
        use_edge_features: bool = False,
        zero_node: bool = False,
        zero_edge_type_ids: list | None = None,
    ):
        super().__init__()
        self.edge_drop = edge_drop
        self.use_edge_features = bool(use_edge_features)
        self.zero_node = bool(zero_node)
        ids = [int(t) for t in (zero_edge_type_ids or [])]
        self.register_buffer(
            "zero_edge_type_ids",
            torch.tensor(ids, dtype=torch.long),
            persistent=False,
        )
        self.in_mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.edge_emb = nn.Embedding(num_relations * 2, edge_dim)
        self.b1 = GINEBlock(hidden_dim, edge_dim, dropout)
        self.b2 = GINEBlock(hidden_dim, edge_dim, dropout)
        self.b3 = GINEBlock(hidden_dim, edge_dim, dropout)
        self.readout = AttentionalAggregation(
            gate_nn=nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 1),
            )
        )
        head_in = hidden_dim * 2
        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, head_in // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_in // 2, num_classes),
        )

    def forward(self, x, edge_index, edge_type, batch):
        if self.zero_node:
            x = torch.zeros_like(x)
        else:
            zero_mask = x.abs().sum(dim=1, keepdim=True) == 0
            if bool(zero_mask.any()):
                x = torch.where(
                    zero_mask,
                    torch.randn_like(x) * ZERO_VECTOR_NOISE_SCALE,
                    x,
                )
        x = self.in_mlp(x)
        if self.training and self.edge_drop > 0:
            kept_index, kept_type = edge_index, edge_type
            edge_index, edge_mask = dropout_edge(
                edge_index, p=self.edge_drop, training=True,
            )
            edge_type = edge_type[edge_mask]
            if edge_index.numel() == 0:
                edge_index, edge_type = kept_index, kept_type
        if self.use_edge_features:
            edge_attr = self.edge_emb(edge_type)
            edge_attr = zero_selected_edge_rows(
                edge_attr, edge_type, self.zero_edge_type_ids,
            )
        else:
            edge_attr = torch.zeros(
                edge_type.size(0),
                self.edge_emb.embedding_dim,
                device=x.device,
                dtype=x.dtype,
            )
        h = self.b1(x, edge_index, edge_attr)
        h = self.b2(h, edge_index, edge_attr)
        h = self.b3(h, edge_index, edge_attr)
        g = self.readout(h, batch)
        local_root = _PENDING_ROOT["index"]
        if local_root is None:
            n_graphs = int(batch.max().item()) + 1 if batch.numel() else 0
            counts = torch.bincount(batch, minlength=max(n_graphs, 1))
            ptr = torch.zeros(n_graphs, device=h.device, dtype=torch.long)
            if n_graphs > 1:
                ptr[1:] = torch.cumsum(counts[:-1], dim=0)
            h_root = h[ptr]
        else:
            root_ids = global_root_index(batch, local_root)
            h_root = h[root_ids]
        g = torch.cat([g, h_root], dim=-1)
        return self.head(g)
