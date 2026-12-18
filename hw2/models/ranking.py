"""Сборка пользовательских кандидатов из i2i-списков и финальное ранжирование."""

import numpy as np
from catboost import CatBoostRanker, Pool

from . import config
from .metrics import evaluate_rankings

FINAL_FEATURES = [
    "max_rel",
    "mean_rel",
    "max_attr",
    "mean_attr",
    "support",
    "min_best_rank",
    "max_n_sources",
    "max_tfidf_cos",
    "max_lsa_cos",
    "max_als_cos",
    "max_sasrec_cos",
    "cand_log_users",
    "cand_log_inter",
    "cand_pos_rate",
    "hist_interactions",
    "hist_pos_rate",
    "n_anchors",
]


class UserHistory:
    """Быстрый доступ к взаимодействиям пользователя: они сгруппированы по user_idx."""

    def __init__(self, data):
        self.data = data
        self.n_users = len(data["user_id"])
        self.catalog_size = int(data["catalog_size"][0])
        self.user_ptr = np.searchsorted(
            data["user_idx"], np.arange(self.n_users + 1)
        )

    def rows(self, user):
        start, stop = self.user_ptr[user], self.user_ptr[user + 1]
        return (
            self.data["item_idx"][start:stop],
            self.data["rating"][start:stop],
            self.data["split"][start:stop],
        )

    def anchors(self, user, anchor_splits):
        items, rating, split = self.rows(user)
        keep = (rating == 1) & np.isin(split, anchor_splits)
        return items[keep]

    def seen(self, user, seen_splits):
        items, rating, split = self.rows(user)
        return items[np.isin(split, seen_splits)]


def _gather_positions(starts, lengths):
    total = int(lengths.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    cumulative = np.cumsum(lengths)
    offsets = np.arange(total) - np.repeat(cumulative - lengths, lengths)
    return np.repeat(starts, lengths) + offsets


def _gather_user_pairs(anchors, seen, lists):
    if len(anchors) == 0:
        return None
    starts = lists.anchor_ptr[anchors]
    ends = lists.anchor_ptr[anchors + 1]
    lengths = ends - starts
    if lengths.sum() == 0:
        return None
    positions = _gather_positions(starts, lengths)
    anchor_rep = np.repeat(anchors, lengths)
    cand = lists.cand[positions]
    keep = ~np.isin(cand, seen)
    if not keep.any():
        return None
    return anchor_rep[keep], cand[keep], positions[keep]


def user_candidate_matrix(
    user, history, lists, stats, anchor_splits, seen_splits
):
    """Агрегированные признаки кандидатов пользователя из списков опорных объектов."""
    items, ratings, splits = history.rows(user)
    anchors = items[(ratings == 1) & np.isin(splits, anchor_splits)]
    seen = items[np.isin(splits, seen_splits)]
    gathered = _gather_user_pairs(anchors, seen, lists)
    hist_interactions = len(seen)
    hist_positive = int(((ratings == 1) & np.isin(splits, seen_splits)).sum())
    hist_pos_rate = hist_positive / hist_interactions if hist_interactions else 0.0
    base = {
        "hist_interactions": float(hist_interactions),
        "hist_pos_rate": hist_pos_rate,
        "n_anchors": float(len(anchors)),
    }
    if gathered is None:
        return np.zeros(0, dtype=np.int32), np.zeros((0, len(FINAL_FEATURES)), dtype=np.float32), base
    _, cand, positions = gathered
    order = np.argsort(cand, kind="stable")
    cand_sorted = cand[order]
    positions = positions[order]
    boundaries = np.flatnonzero(
        np.concatenate(([True], cand_sorted[1:] != cand_sorted[:-1]))
    )
    unique_cand = cand_sorted[boundaries]
    rel = lists.rel[positions]
    attr = lists.attr[positions] if lists.attr is not None else np.zeros(len(positions), dtype=np.float32)
    support = np.diff(np.concatenate([boundaries, [len(cand_sorted)]])).astype(np.float32)
    matrix = np.empty((len(unique_cand), len(FINAL_FEATURES)), dtype=np.float32)
    columns = {
        "max_rel": np.maximum.reduceat(rel, boundaries),
        "mean_rel": np.add.reduceat(rel, boundaries) / support,
        "max_attr": np.maximum.reduceat(attr, boundaries),
        "mean_attr": np.add.reduceat(attr, boundaries) / support,
        "support": support,
        "min_best_rank": np.minimum.reduceat(
            lists.best_rank[positions].astype(np.float32), boundaries
        ),
        "max_n_sources": np.maximum.reduceat(
            lists.n_sources[positions].astype(np.float32), boundaries
        ),
        "max_tfidf_cos": np.maximum.reduceat(lists.tfidf_cos[positions], boundaries),
        "max_lsa_cos": np.maximum.reduceat(lists.lsa_cos[positions], boundaries),
        "max_als_cos": np.maximum.reduceat(lists.als_cos[positions], boundaries),
        "max_sasrec_cos": np.maximum.reduceat(lists.sasrec_cos[positions], boundaries),
        "cand_log_users": np.log1p(stats["users"][unique_cand]),
        "cand_log_inter": np.log1p(stats["interactions"][unique_cand]),
        "cand_pos_rate": stats["pos_rate"][unique_cand],
        "hist_interactions": np.full(len(unique_cand), base["hist_interactions"], dtype=np.float32),
        "hist_pos_rate": np.full(len(unique_cand), base["hist_pos_rate"], dtype=np.float32),
        "n_anchors": np.full(len(unique_cand), base["n_anchors"], dtype=np.float32),
    }
    for column, name in enumerate(FINAL_FEATURES):
        matrix[:, column] = columns[name]
    return unique_cand.astype(np.int32), matrix, base


def target_labels(data, target_split):
    """Словарь user -> (items, ratings) для целевого сплита."""
    mask = data["split"] == target_split
    users = data["user_idx"][mask]
    items = data["item_idx"][mask]
    ratings = data["rating"][mask]
    order = np.argsort(users, kind="stable")
    users, items, ratings = users[order], items[order], ratings[order]
    boundaries = np.flatnonzero(np.concatenate(([True], users[1:] != users[:-1])))
    result = {}
    for start, end in zip(boundaries, np.concatenate((boundaries[1:], [len(users)]))):
        result[int(users[start])] = (items[start:end], ratings[start:end])
    return result


def build_ranker_training_rows(
    data, history, lists, stats, anchor_splits, seen_splits, target_split, users=None, seed=None
):
    """Пары (пользователь, кандидат) с меткой из target_split для обучения финального ранкера."""
    seed = config.SEED if seed is None else seed
    labels_by_user = target_labels(data, target_split)
    if users is None:
        users = sorted(labels_by_user)
    group_parts, cand_parts, feature_parts, label_parts = [], [], [], []
    for user in users:
        if user not in labels_by_user:
            continue
        cand, matrix, _ = user_candidate_matrix(
            user, history, lists, stats, anchor_splits, seen_splits
        )
        if len(cand) == 0:
            continue
        target_items, target_ratings = labels_by_user[user]
        lookup = dict(zip(target_items.tolist(), target_ratings.tolist()))
        labels = np.fromiter(
            (lookup.get(int(item), -1) for item in cand), dtype=np.int8, count=len(cand)
        )
        known = labels >= 0
        if not known.any():
            continue
        group_parts.append(np.full(int(known.sum()), user, dtype=np.int32))
        cand_parts.append(cand[known])
        feature_parts.append(matrix[known])
        label_parts.append(labels[known])
    if not group_parts:
        return {
            "user": np.zeros(0, dtype=np.int32),
            "cand": np.zeros(0, dtype=np.int32),
            "X": np.zeros((0, len(FINAL_FEATURES)), dtype=np.float32),
            "y": np.zeros(0, dtype=np.int8),
        }
    return {
        "user": np.concatenate(group_parts),
        "cand": np.concatenate(cand_parts),
        "X": np.concatenate(feature_parts),
        "y": np.concatenate(label_parts),
    }


def _user_pool(rows):
    order = np.argsort(rows["user"], kind="stable")
    users = rows["user"][order]
    boundaries = np.flatnonzero(np.concatenate(([True], users[1:] != users[:-1])))
    group_index = np.zeros(len(users), dtype=np.int32)
    group_index[boundaries[1:]] = 1
    group_index = np.cumsum(group_index)
    return Pool(
        data=rows["X"][order],
        label=rows["y"][order].astype(np.float32),
        group_id=group_index,
    ), int(group_index.max() + 1) if len(group_index) else 0


def train_final_ranker(train_rows, valid_rows, seed=None, iterations=600):
    seed = config.SEED if seed is None else seed
    train_pool, train_groups = _user_pool(train_rows)
    valid_pool, _ = _user_pool(valid_rows)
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
    return {
        "model": model,
        "tree_count": int(model.tree_count_),
        "train_groups": train_groups,
        "importance": dict(
            zip(FINAL_FEATURES, model.get_feature_importance(type="PredictionValuesChange"))
        ),
    }


def recommend_users(
    data, history, lists, stats, anchor_splits, seen_splits, users, final_model=None, k=None,
    batch_users=512,
):
    """Top-k выдача тремя способами: порядок по релевантности, по аттрактивности, финальный бустер."""
    k = k or config.TOP_K
    recommendations = {"relevance": {}, "attractiveness": {}, "final": {}}
    for user in users:
        recommendations["relevance"][user] = []
        recommendations["attractiveness"][user] = []
        recommendations["final"][user] = []
    for start in range(0, len(users), batch_users):
        batch = users[start:start + batch_users]
        batch_cand, batch_matrix, batch_user_index = [], [], []
        for index, user in enumerate(batch):
            cand, matrix, _ = user_candidate_matrix(
                user, history, lists, stats, anchor_splits, seen_splits
            )
            if len(cand) == 0:
                continue
            order_rel = np.lexsort((cand, -matrix[:, FINAL_FEATURES.index("max_rel")]))
            recommendations["relevance"][user] = cand[order_rel[:k]].tolist()
            order_attr = np.lexsort((cand, -matrix[:, FINAL_FEATURES.index("max_attr")]))
            recommendations["attractiveness"][user] = cand[order_attr[:k]].tolist()
            if final_model is not None:
                batch_cand.append(cand)
                batch_matrix.append(matrix)
                batch_user_index.append(np.full(len(cand), index, dtype=np.int32))
        if final_model is not None and batch_cand:
            cand_concat = np.concatenate(batch_cand)
            matrix_concat = np.concatenate(batch_matrix)
            user_concat = np.concatenate(batch_user_index)
            scores = final_model.predict(matrix_concat)
            for index, user in enumerate(batch):
                mask = user_concat == index
                if not mask.any():
                    continue
                cand = cand_concat[mask]
                user_scores = scores[mask]
                order = np.lexsort((cand, -user_scores))
                recommendations["final"][user] = cand[order[:k]].tolist()
    return recommendations


def popularity_recommendations(history, users, k=None, seen_splits=(0, 1, 2)):
    """Бейзлайн: самые популярные объекты снимка истории, исключая известные пользователю."""
    k = k or config.TOP_K
    data = history.data
    catalog_size = history.catalog_size
    keep = data["split"] == 0
    counts = np.bincount(data["item_idx"][keep], minlength=catalog_size)
    order = np.argsort(-counts, kind="stable")
    result = {}
    for user in users:
        seen = set(history.seen(user, list(seen_splits)).tolist())
        picked = []
        for item in order:
            if int(item) not in seen:
                picked.append(int(item))
                if len(picked) >= k:
                    break
        result[user] = picked
    return result


def test_targets(data, users):
    """Все допустимые положительные цели testRatings для когорты пользователей."""
    n_users = len(data["user_id"])
    per_user = {}
    keep = data["test_rating"] == 1
    users_test = data["test_user"][keep]
    items_test = data["test_item"][keep]
    order = np.argsort(users_test, kind="stable")
    users_test, items_test = users_test[order], items_test[order]
    boundaries = np.flatnonzero(
        np.concatenate(([True], users_test[1:] != users_test[:-1]))
    )
    for start, end in zip(boundaries, np.concatenate((boundaries[1:], [len(users_test)]))):
        per_user[int(users_test[start])] = set(items_test[start:end].tolist())
    return {int(user): per_user.get(int(user), set()) for user in users}


def evaluate_systems(systems, targets, k=10):
    rows = []
    for name, recommendations in systems.items():
        metrics = evaluate_rankings(recommendations, targets, k=k)
        rows.append({"system": name, **metrics})
    return rows


def _aggregate_with_rank(anchor_ptr, cand, rel, best_rank, anchors, seen):
    if len(anchors) == 0:
        empty_i = np.zeros(0, dtype=np.int32)
        empty_f = np.zeros(0, dtype=np.float32)
        return empty_i, empty_f, empty_f
    starts = anchor_ptr[anchors]
    ends = anchor_ptr[anchors + 1]
    lengths = ends - starts
    if lengths.sum() == 0:
        empty_i = np.zeros(0, dtype=np.int32)
        empty_f = np.zeros(0, dtype=np.float32)
        return empty_i, empty_f, empty_f
    positions = _gather_positions(starts, lengths)
    cand_u = cand[positions]
    keep = ~np.isin(cand_u, seen)
    if not keep.any():
        empty_i = np.zeros(0, dtype=np.int32)
        empty_f = np.zeros(0, dtype=np.float32)
        return empty_i, empty_f, empty_f
    positions = positions[keep]
    cand_u = cand_u[keep]
    order = np.argsort(cand_u, kind="stable")
    cand_sorted = cand_u[order]
    positions = positions[order]
    boundaries = np.flatnonzero(
        np.concatenate(([True], cand_sorted[1:] != cand_sorted[:-1]))
    )
    unique_cand = cand_sorted[boundaries]
    max_rel = np.maximum.reduceat(rel[positions], boundaries)
    min_rank = np.minimum.reduceat(best_rank[positions].astype(np.float32), boundaries)
    return unique_cand.astype(np.int32), max_rel.astype(np.float32), min_rank


def evaluate_user_pools(
    data, history, union, rel_scores, lists, anchor_splits, seen_splits, target_split,
    m_limits=(10, 50, 100),
):
    """Recall@M пользовательских пулов до и после фильтра релевантности (одни и те же пользователи).

    «До» — union-списки, «после» — списки, прошедшие порог релевантности.
    Для каждого пула считаются два порядка: по скору релевантности и по лучшему
    рангу в источнике (retrieval order); Recall@M — микро-усреднение по пользователям.
    """
    labels_by_user = target_labels(data, target_split)
    recall = {
        m: {name: 0.0 for name in ("before_relevance", "after_relevance", "before_retrieval", "after_retrieval")}
        for m in m_limits
    }
    recall_pool = {"before": 0.0, "after": 0.0}
    targets_total = 0
    users_evaluated = 0
    pool_before, pool_after, empty_after = 0.0, 0.0, 0
    configurations = (
        ("before", (union.anchor_ptr, union.cand, rel_scores, union.best_rank)),
        ("after", (lists.anchor_ptr, lists.cand, lists.rel, lists.best_rank)),
    )
    for user in sorted(labels_by_user):
        target_items, target_ratings = labels_by_user[user]
        positives = np.zeros(history.catalog_size, dtype=bool)
        positive_items = target_items[target_ratings == 1]
        if len(positive_items) == 0:
            continue
        positives[positive_items] = True
        anchors = history.anchors(user, anchor_splits)
        if len(anchors) == 0:
            continue
        seen = history.seen(user, seen_splits)
        users_evaluated += 1
        targets_total += len(positive_items)
        for name, (pointer, cand, score, rank) in configurations:
            unique_cand, max_rel, min_rank = _aggregate_with_rank(
                pointer, cand, score, rank, anchors, seen
            )
            hits_in_pool = int(positives[unique_cand].sum()) if len(unique_cand) else 0
            recall_pool[name] += hits_in_pool
            if name == "before":
                pool_before += len(unique_cand)
            else:
                pool_after += len(unique_cand)
                if len(unique_cand) == 0:
                    empty_after += 1
            by_relevance = np.lexsort((unique_cand, -max_rel))
            by_retrieval = np.lexsort((unique_cand, -max_rel, min_rank))
            for m in m_limits:
                recall[m][f"{name}_relevance"] += int(positives[unique_cand[by_relevance[:m]]].sum())
                recall[m][f"{name}_retrieval"] += int(positives[unique_cand[by_retrieval[:m]]].sum())
    users = max(users_evaluated, 1)
    denominator = max(targets_total, 1)
    return {
        "users": users_evaluated,
        "targets": targets_total,
        "mean_pool": {"before": pool_before / users, "after": pool_after / users},
        "empty_after": empty_after,
        "recall_pool": {k: v / denominator for k, v in recall_pool.items()},
        "recall_at_m": {
            m: {k: v / denominator for k, v in values.items()} for m, values in recall.items()
        },
    }


def run_stage(
    data, history, lists, stats, cache_dir=None, seed=None, iterations=600, k=None,
):
    from pathlib import Path

    from catboost import CatBoostRanker

    cache_dir = Path(cache_dir) if cache_dir is not None else config.CACHE_DIR
    paths = {
        "train": cache_dir / "final_rows_train.npz",
        "valid": cache_dir / "final_rows_valid.npz",
    }
    if paths["train"].exists() and paths["valid"].exists():
        train_rows = dict(np.load(paths["train"]))
        valid_rows = dict(np.load(paths["valid"]))
    else:
        train_rows = build_ranker_training_rows(
            data, history, lists, stats, anchor_splits=[0], seen_splits=[0], target_split=1,
            seed=seed,
        )
        valid_rows = build_ranker_training_rows(
            data, history, lists, stats, anchor_splits=[0, 1], seen_splits=[0, 1], target_split=2,
            seed=seed,
        )
        np.savez(paths["train"], **train_rows)
        np.savez(paths["valid"], **valid_rows)
    model_path = cache_dir / "final_model.cbm"
    if model_path.exists():
        model = CatBoostRanker()
        model.load_model(str(model_path))
    else:
        trained = train_final_ranker(train_rows, valid_rows, seed=seed, iterations=iterations)
        model = trained["model"]
        model.save_model(str(model_path))
    n_users = len(data["user_id"])
    has_history_positive = (
        np.bincount(data["user_idx"][data["rating"] == 1], minlength=n_users) > 0
    )
    has_test_positive = (
        np.bincount(data["test_user"][data["test_rating"] == 1], minlength=n_users) > 0
    )
    cohort_mask = has_history_positive & has_test_positive
    cohort = np.flatnonzero(cohort_mask).tolist()
    targets = test_targets(data, cohort)
    popularity = popularity_recommendations(history, cohort, k=k)
    personal = recommend_users(
        data, history, lists, stats, anchor_splits=[0, 1, 2], seen_splits=[0, 1, 2],
        users=cohort, final_model=model, k=k,
    )
    systems = {"popularity": popularity, **personal}
    metric_rows = evaluate_systems(systems, targets, k=k or config.TOP_K)
    return {
        "train_rows": train_rows,
        "valid_rows": valid_rows,
        "model": model,
        "tree_count": int(model.tree_count_),
        "importance": dict(
            zip(FINAL_FEATURES, model.get_feature_importance(type="PredictionValuesChange"))
        ),
        "cohort": cohort,
        "excluded": {
            "users_total": n_users,
            "no_history_positive": int((~has_history_positive).sum()),
            "no_test_positive": int((~has_test_positive).sum()),
            "excluded": int((~cohort_mask).sum()),
        },
        "targets": targets,
        "systems": systems,
        "metrics": metric_rows,
        "k": k or config.TOP_K,
    }
