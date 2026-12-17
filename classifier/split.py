from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

DEFAULT_VAL_FRAC = 0.10
DEFAULT_GRAPH_CAP = 0.15


def assign_inner_project_val(
    project_names,
    dominant_labels,
    n_graphs,
    *,
    val_frac: float = DEFAULT_VAL_FRAC,
    graph_cap: float = DEFAULT_GRAPH_CAP,
    random_state: int = 0,
):
    names = np.asarray(project_names)
    labels = np.asarray(dominant_labels, dtype=int)
    counts = np.asarray(n_graphs, dtype=int)
    n = int(names.shape[0])
    if labels.shape[0] != n or counts.shape[0] != n:
        raise ValueError("project_names, dominant_labels, n_graphs length mismatch")
    if n == 0:
        raise ValueError("inner project split: no projects")
    if n == 1:
        return np.array([0], dtype=int), np.array([], dtype=int)

    total = int(counts.sum())
    cap = max(1, int(np.floor(total * graph_cap)))
    target = max(1, min(cap, int(round(total * val_frac))))
    rng = np.random.RandomState(random_state)

    by_lab: dict[int, list[int]] = {}
    for i in np.argsort(names, kind="mergesort"):
        by_lab.setdefault(int(labels[i]), []).append(int(i))

    candidates: list[int] = []
    leftovers: list[int] = []
    for lab in sorted(by_lab):
        group = np.asarray(by_lab[lab], dtype=int)
        group = group[rng.permutation(len(group))]
        n_want = int(round(len(group) * val_frac))
        candidates.extend(int(i) for i in group[:n_want])
        leftovers.extend(int(i) for i in group[n_want:])

    def pack_key(i: int):
        return (int(counts[i]), str(names[i]))

    val: list[int] = []
    val_g = 0

    def try_add(i: int) -> None:
        nonlocal val_g
        if i in val:
            return
        extra = int(counts[i])
        if val_g + extra <= cap:
            val.append(i)
            val_g += extra

    for i in sorted(candidates, key=pack_key):
        try_add(i)
    if val_g < target:
        for i in sorted(leftovers, key=pack_key):
            if val_g >= target:
                break
            try_add(i)
    if not val:
        for i in sorted(range(n), key=pack_key):
            if int(counts[i]) <= cap:
                val = [i]
                val_g = int(counts[i])
                break

    val_set = set(val)
    train = np.array([i for i in range(n) if i not in val_set], dtype=int)
    val_arr = np.array(sorted(val_set), dtype=int)

    while (
        val_arr.size > 0
        and int(counts[val_arr].sum()) > int(counts[train].sum())
    ):
        largest = int(val_arr[np.argmax(counts[val_arr])])
        val_arr = val_arr[val_arr != largest]
        train = np.sort(np.concatenate([train, np.array([largest], dtype=int)]))

    if val_arr.size == 0:
        return np.arange(n, dtype=int), np.array([], dtype=int)
    return np.sort(train), np.sort(val_arr)


def assign_inner_instance_val(
    labels,
    *,
    val_frac: float = DEFAULT_VAL_FRAC,
    random_state: int = 0,
):
    y = np.asarray(labels)
    n = int(y.shape[0])
    if n == 0:
        raise ValueError("inner instance split: empty")
    if n == 1:
        return np.array([0], dtype=int), np.array([], dtype=int)
    n_val = max(1, int(round(n * val_frac)))
    n_val = min(n_val, n - 1)
    idx = np.arange(n)
    try:
        train_idx, val_idx = train_test_split(
            idx, test_size=n_val, stratify=y, random_state=random_state,
        )
    except ValueError:
        train_idx, val_idx = train_test_split(
            idx, test_size=n_val, stratify=None, random_state=random_state,
        )
    return (
        np.sort(np.asarray(train_idx, dtype=int)),
        np.sort(np.asarray(val_idx, dtype=int)),
    )
