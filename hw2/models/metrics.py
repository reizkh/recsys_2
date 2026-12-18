"""Метрики ранжирования: NDCG@k, Recall@k и NDCG@k внутри групп."""

import numpy as np


def dcg_at_k(ranked_targets, k):
    discounted = ranked_targets[:k] / np.log2(np.arange(2, min(len(ranked_targets), k) + 2))
    return float(discounted.sum())


def ndcg_at_k(ranked_targets, k):
    ranked_targets = np.asarray(ranked_targets, dtype=np.float64)
    dcg = dcg_at_k(ranked_targets, k)
    ideal = np.sort(ranked_targets)[::-1]
    idcg = dcg_at_k(ideal, k)
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_rankings(rankings, targets, k=10):
    """rankings: dict user -> list/array item ids (в порядке убывания score).

    targets: dict user -> set положительных объектов (все допустимые цели).
    Возвращает средние NDCG@k, Recall@k (в том числе HitRate@k) по пользователям.
    """
    users = list(targets)
    ndcg_sum, recall_sum, hit_sum, nonempty = 0.0, 0.0, 0.0, 0
    total_hits, total_targets = 0, 0
    for user in users:
        relevant = targets[user]
        if not relevant:
            continue
        ranked = list(rankings.get(user, []))[:k]
        flags = np.asarray([1.0 if item in relevant else 0.0 for item in ranked], dtype=np.float64)
        padded = np.zeros(k, dtype=np.float64)
        padded[: len(flags)] = flags
        ndcg_sum += ndcg_at_k(padded, k)
        hits = flags.sum()
        recall_sum += hits / len(relevant)
        total_hits += hits
        total_targets += len(relevant)
        hit_sum += 1.0 if hits > 0 else 0.0
        nonempty += 1
    n = max(nonempty, 1)
    return {
        "users": nonempty,
        "ndcg": ndcg_sum / n,
        "recall": recall_sum / n,
        "micro_recall": total_hits / max(total_targets, 1),
        "hit_rate": hit_sum / n,
        "targets": total_targets,
    }


def group_ndcg(group_ids, scores, targets, k=10):
    """NDCG@k внутри групп (пользователь — опорный объект).

    Группы без положительных целей пропускаются (знаменатель IDCG равен нулю).
    Возвращает средний NDCG@k, число групп и число групп с неоднородными метками.
    """
    order = np.lexsort((-scores, group_ids))
    group_sorted = group_ids[order]
    target_sorted = targets[order].astype(np.float64)
    boundaries = np.flatnonzero(np.concatenate(([True], group_sorted[1:] != group_sorted[:-1])))
    ends = np.concatenate((boundaries[1:], [len(group_sorted)]))
    values, informative, used = [], 0, 0
    for start, end in zip(boundaries, ends):
        truth = target_sorted[start:end]
        positives = truth.sum()
        if positives == 0:
            continue
        values.append(ndcg_at_k(truth, k))
        used += 1
        if 0 < positives < len(truth):
            informative += 1
    return {
        "ndcg": float(np.mean(values)) if values else 0.0,
        "groups": used,
        "informative_groups": informative,
        "items": int(len(group_ids)),
    }
