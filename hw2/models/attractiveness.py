"""Модель аттрактивности: группы (пользователь, опорный объект) и CatBoost Ranker."""

import numpy as np
from catboost import CatBoostRanker, Pool

from . import config
from .features import PAIR_FEATURE_NAMES
from .metrics import group_ndcg


def build_group_rows(data, lists, anchor_splits, target_split, seed=None, anchors_per_user=None):
    """Пары (пользователь, опорный объект, кандидат) с отложенной оценкой пользователя.

    Опорные объекты берутся из положительных взаимодействий указанных сплитов,
    кандидаты — из отфильтрованных списков этих опорных объектов. Цели — оценки
    пользователя из target_split (1 — положительная, 0 — отрицательная).
    """
    seed = config.SEED if seed is None else seed
    rng = np.random.default_rng(seed)
    catalog_size = int(data["catalog_size"][0])

    anchor_mask = (data["rating"] == 1) & np.isin(data["split"], anchor_splits)
    anchors_by_user = {}
    for user, item in zip(data["user_idx"][anchor_mask], data["item_idx"][anchor_mask]):
        anchors_by_user.setdefault(int(user), []).append(int(item))

    target_mask = data["split"] == target_split
    target_items = {}
    target_values = {}
    order = np.argsort(data["user_idx"][target_mask], kind="stable")
    users_sorted = data["user_idx"][target_mask][order]
    items_sorted = data["item_idx"][target_mask][order]
    ratings_sorted = data["rating"][target_mask][order]
    boundaries = np.flatnonzero(np.concatenate(([True], users_sorted[1:] != users_sorted[:-1])))
    starts = boundaries
    ends = np.concatenate((boundaries[1:], [len(users_sorted)]))
    for start, end in zip(starts, ends):
        user = int(users_sorted[start])
        target_items[user] = items_sorted[start:end]
        target_values[user] = ratings_sorted[start:end]

    group_parts, user_parts, anchor_parts, cand_parts, target_parts = [], [], [], [], []
    for user in sorted(anchors_by_user):
        if user not in target_items:
            continue
        anchors = anchors_by_user[user]
        if anchors_per_user is not None and len(anchors) > anchors_per_user:
            anchors = rng.choice(anchors, size=anchors_per_user, replace=False)
        targets = dict(zip(target_items[user].tolist(), target_values[user].tolist()))
        rows_a, rows_c, rows_t = [], [], []
        for anchor in anchors:
            start, stop = lists.anchor_ptr[anchor], lists.anchor_ptr[anchor + 1]
            if stop <= start:
                continue
            candidates = lists.cand[start:stop]
            labels = np.fromiter(
                (targets.get(int(item), -1) for item in candidates),
                dtype=np.int8,
                count=len(candidates),
            )
            known = labels >= 0
            if known.any():
                rows_a.append(np.full(int(known.sum()), anchor, dtype=np.int32))
                rows_c.append(candidates[known])
                rows_t.append(labels[known])
        if not rows_a:
            continue
        anchors_concat = np.concatenate(rows_a)
        group_parts.append(user * catalog_size + anchors_concat.astype(np.int64))
        user_parts.append(np.full(len(anchors_concat), user, dtype=np.int32))
        anchor_parts.append(anchors_concat)
        cand_parts.append(np.concatenate(rows_c))
        target_parts.append(np.concatenate(rows_t))
    if not group_parts:
        empty_int64 = np.zeros(0, dtype=np.int64)
        return {
            "group": empty_int64,
            "user": np.zeros(0, dtype=np.int32),
            "anchor": np.zeros(0, dtype=np.int32),
            "cand": np.zeros(0, dtype=np.int32),
            "target": np.zeros(0, dtype=np.int8),
            "rel": np.zeros(0, dtype=np.float32),
        }
    group = np.concatenate(group_parts)
    anchor = np.concatenate(anchor_parts)
    cand = np.concatenate(cand_parts)
    keys = anchor.astype(np.int64) * lists.catalog_size + cand
    rel_position = lists.lookup(keys)
    rel = np.where(rel_position >= 0, lists.rel[np.maximum(rel_position, 0)], 0.0).astype(
        np.float32
    )
    return {
        "group": group,
        "user": np.concatenate(user_parts),
        "anchor": anchor,
        "cand": cand,
        "target": np.concatenate(target_parts).astype(np.int8),
        "rel": rel,
    }


ATTRACTIVENESS_FEATURES = PAIR_FEATURE_NAMES + ["rel_score"]


def group_features(builder, rows):
    pair_matrix = builder.frame(rows["anchor"], rows["cand"])
    return np.ascontiguousarray(
        np.concatenate([pair_matrix, rows["rel"][:, None]], axis=1), dtype=np.float32
    )


def _mixed_group_mask(group, target):
    order = np.argsort(group, kind="stable")
    sorted_group = group[order]
    sorted_target = target[order]
    boundaries = np.flatnonzero(
        np.concatenate(([True], sorted_group[1:] != sorted_group[:-1]))
    )
    ends = np.concatenate((boundaries[1:], [len(sorted_group)]))
    keep = np.zeros(len(group), dtype=bool)
    for start, end in zip(boundaries, ends):
        values = sorted_target[start:end]
        if values.min() == 0 and values.max() == 1:
            keep[order[start:end]] = True
    return keep


def _group_pool(rows, X, mask=None):
    if mask is None:
        mask = _mixed_group_mask(rows["group"], rows["target"])
    groups = rows["group"][mask]
    targets = rows["target"][mask].astype(np.float32)
    matrix = X[mask]
    order = np.argsort(groups, kind="stable")
    groups_sorted = groups[order]
    boundaries = np.flatnonzero(
        np.concatenate(([True], groups_sorted[1:] != groups_sorted[:-1]))
    )
    group_index = np.zeros(len(groups_sorted), dtype=np.int32)
    group_index[boundaries[1:]] = 1
    group_index = np.cumsum(group_index)
    pool = Pool(
        data=matrix[order],
        label=targets[order],
        group_id=group_index,
    )
    return pool, int(group_index.max() + 1) if len(group_index) else 0


def train_attractiveness_model(train_rows, train_X, valid_rows, valid_X, seed=None, iterations=600):
    seed = config.SEED if seed is None else seed
    train_pool, train_groups = _group_pool(train_rows, train_X)
    valid_pool, _ = _group_pool(valid_rows, valid_X)
    model = CatBoostRanker(
        iterations=iterations,
        depth=6,
        learning_rate=0.05,
        loss_function="PairLogit",
        eval_metric="NDCG:top=10",
        l2_leaf_reg=5,
        random_seed=seed,
        thread_count=12,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(train_pool, eval_set=valid_pool, early_stopping_rounds=60, verbose=False)
    importance = model.get_feature_importance(type="PredictionValuesChange")
    return {
        "model": model,
        "tree_count": int(model.tree_count_),
        "train_groups": train_groups,
        "importance": dict(zip(ATTRACTIVENESS_FEATURES, importance)),
    }


def score_pairs(model, builder, anchor, cand, rel, batch=200_000):
    total = len(anchor)
    scores = np.empty(total, dtype=np.float32)
    for start in range(0, total, batch):
        stop = min(start + batch, total)
        features = builder.frame(anchor[start:stop], cand[start:stop])
        features = np.concatenate([features, rel[start:stop, None]], axis=1)
        scores[start:stop] = model.predict(features).astype(np.float32)
    return scores


def compare_orders(rows, attractiveness_scores, k=10):
    """NDCG@k на одном и том же наборе пар: порядок по релевантности и по аттрактивности."""
    by_relevance = group_ndcg(rows["group"], rows["rel"], rows["target"], k=k)
    by_attractiveness = group_ndcg(
        rows["group"], attractiveness_scores, rows["target"], k=k
    )
    mixed = _mixed_group_mask(rows["group"], rows["target"])
    by_relevance_mixed = group_ndcg(
        rows["group"][mixed], rows["rel"][mixed], rows["target"][mixed], k=k
    )
    by_attractiveness_mixed = group_ndcg(
        rows["group"][mixed],
        attractiveness_scores[mixed],
        rows["target"][mixed],
        k=k,
    )
    return {
        "all": {"relevance": by_relevance, "attractiveness": by_attractiveness},
        "mixed": {"relevance": by_relevance_mixed, "attractiveness": by_attractiveness_mixed},
    }


ROW_KEYS = ("group", "user", "anchor", "cand", "target", "rel")


def load_or_build_rows(data, lists, cache_dir, seed=None):
    rows_cache = cache_dir / "attractiveness_rows.npz"
    if rows_cache.exists():
        loaded = np.load(rows_cache)
        train_rows = {key: loaded[f"train_{key}"] for key in ROW_KEYS}
        valid_rows = {key: loaded[f"valid_{key}"] for key in ROW_KEYS}
        return train_rows, valid_rows
    train_rows = build_group_rows(data, lists, anchor_splits=[0], target_split=1, seed=seed)
    valid_rows = build_group_rows(data, lists, anchor_splits=[0, 1], target_split=2, seed=seed)
    payload = {}
    for key in ROW_KEYS:
        payload[f"train_{key}"] = train_rows[key]
        payload[f"valid_{key}"] = valid_rows[key]
    np.savez(rows_cache, **payload)
    return train_rows, valid_rows


def run_stage(data, lists, builder, cache_dir=None, seed=None, iterations=600):
    from catboost import CatBoostRanker
    from pathlib import Path

    cache_dir = Path(cache_dir) if cache_dir is not None else config.CACHE_DIR
    train_rows, valid_rows = load_or_build_rows(data, lists, cache_dir, seed=seed)
    features_cache = cache_dir / "attractiveness_features.npz"
    model_path = cache_dir / "attractiveness_model.cbm"
    features = np.load(features_cache) if features_cache.exists() else None
    if model_path.exists():
        model = CatBoostRanker()
        model.load_model(str(model_path))
        if features is not None:
            X_valid = features["X_valid"]
        else:
            X_valid = group_features(builder, valid_rows)
    else:
        if features is not None:
            X_train, X_valid = features["X_train"], features["X_valid"]
        else:
            X_train = group_features(builder, train_rows)
            X_valid = group_features(builder, valid_rows)
            np.savez(features_cache, X_train=X_train, X_valid=X_valid)
        trained = train_attractiveness_model(
            train_rows, X_train, valid_rows, X_valid, seed=seed, iterations=iterations
        )
        model = trained["model"]
        model.save_model(str(model_path))
    scores_path = cache_dir / "attractiveness_scores.npy"
    if scores_path.exists():
        attr_scores = np.load(scores_path)
    else:
        attr_scores = score_pairs(model, builder, lists.anchor, lists.cand, lists.rel)
        np.save(scores_path, attr_scores)
    valid_scores = model.predict(X_valid).astype(np.float32)
    del X_valid, features
    orders = compare_orders(valid_rows, valid_scores)
    importance = dict(
        zip(ATTRACTIVENESS_FEATURES, model.get_feature_importance(type="PredictionValuesChange"))
    )
    return {
        "train_rows": train_rows,
        "valid_rows": valid_rows,
        "model": model,
        "tree_count": int(model.tree_count_),
        "importance": importance,
        "attr_scores": attr_scores,
        "valid_scores": valid_scores,
        "orders": orders,
    }
