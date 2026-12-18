"""Модель релевантности: авто-разметка пар, CatBoost-регрессия и фильтр списков.

Авто-разметка: для каждой пары считается средний перцентиль двух сигналов —
лексического косинуса TF-IDF и косинуса LSA-эмбеддингов текстового энкодера.
Градуированная цель r_auto ∈ (0, 1] — сила связи; бинарная метка «связан» —
попадание в верхний хвост r_auto (RELATED_QUANTILE). Модель релевантности —
CatBoost-регрессия на r_auto; фильтр — порог по предсказанию модели,
выбираемый на валидации под целевую точность по метке «связан».
"""

import numpy as np
from catboost import CatBoostRegressor
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score

from . import config
from .features import PAIR_FEATURE_NAMES


def auto_label(tfidf_cos, lsa_cos, related_quantile=None):
    """Градуированная авто-метка r_auto и бинарная метка «связан»."""
    related_quantile = config.RELATED_QUANTILE if related_quantile is None else related_quantile
    n = len(tfidf_cos)
    lex_rank = rankdata(tfidf_cos, method="average") / n
    lsa_rank = rankdata(lsa_cos, method="average") / n
    target = (0.5 * (lex_rank + lsa_rank)).astype(np.float32)
    cutoff = float(np.quantile(target, related_quantile))
    related = (target >= cutoff).astype(np.uint8)
    thresholds = {
        "related_quantile": related_quantile,
        "auto_cutoff": cutoff,
        "lex_cutoff": float(np.quantile(tfidf_cos, related_quantile)),
        "lsa_cutoff": float(np.quantile(lsa_cos, related_quantile)),
        "median_tfidf_cos": float(np.median(tfidf_cos)),
        "median_lsa_cos": float(np.median(lsa_cos)),
    }
    return target, related, thresholds


def prepare_relevance_dataset(builder, union, size=400_000, seed=None, cache=None):
    cache = cache or (config.CACHE_DIR / "relevance_dataset.npz")
    if cache.exists():
        loaded = np.load(cache, allow_pickle=True)
        return {
            "sample_position": loaded["sample_position"],
            "X": loaded["X"],
            "target": loaded["target"],
            "related": loaded["related"],
            "split": loaded["split"],
            "thresholds": loaded["thresholds"].item(),
        }
    seed = config.SEED if seed is None else seed
    rng = np.random.default_rng(seed)
    size = min(size, len(union.anchor))
    position = rng.choice(len(union.anchor), size=size, replace=False)
    X = builder.frame(union.anchor[position], union.cand[position])
    tfidf_column = PAIR_FEATURE_NAMES.index("tfidf_cos")
    lsa_column = PAIR_FEATURE_NAMES.index("lsa_cos")
    target, related, thresholds = auto_label(X[:, tfidf_column], X[:, lsa_column])
    draws = rng.random(size)
    split = np.where(draws < 0.70, 0, np.where(draws < 0.85, 1, 2)).astype(np.int8)
    np.savez(
        cache,
        sample_position=position,
        X=X,
        target=target,
        related=related,
        split=split,
        thresholds=np.asarray([thresholds], dtype=object),
    )
    return {
        "sample_position": position,
        "X": X,
        "target": target,
        "related": related,
        "split": split,
        "thresholds": thresholds,
    }


def select_threshold(y_true, scores, target_precision=0.90):
    """Минимальный порог, при котором точность по метке «связан» не ниже цели."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    order = np.argsort(-scores)
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(y_true.sum(), 1)
    valid = precision >= target_precision
    if not valid.any():
        return {"threshold": float(scores.max() + 1e-6), "precision": 0.0, "recall": 0.0}
    chosen = int(np.flatnonzero(valid).max())
    return {
        "threshold": float(scores[order][chosen]),
        "precision": float(precision[chosen]),
        "recall": float(recall[chosen]),
    }


def classification_metrics(y_true, scores, threshold):
    predicted = scores >= threshold
    tp = int(((y_true == 1) & predicted).sum())
    fp = int(((y_true == 0) & predicted).sum())
    fn = int(((y_true == 1) & ~predicted).sum())
    tn = int(((y_true == 0) & ~predicted).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": tn / max(tn + fp, 1),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
    }


def threshold_curve(y_true, scores, grid_size=200):
    quantiles = np.linspace(0, 1, grid_size)
    thresholds = np.unique(np.quantile(scores, quantiles))
    rows = []
    for threshold in thresholds:
        metrics = classification_metrics(y_true, scores, threshold)
        rows.append(
            {
                "threshold": float(threshold),
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
            }
        )
    return rows


def fit_relevance_model(dataset, seed=None):
    seed = config.SEED if seed is None else seed
    X, target, split = dataset["X"], dataset["target"], dataset["split"]
    train = split == 0
    validation = split == 1
    model = CatBoostRegressor(
        iterations=1000,
        depth=6,
        learning_rate=0.05,
        loss_function="RMSE",
        eval_metric="RMSE",
        l2_leaf_reg=5,
        random_seed=seed,
        thread_count=12,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(
        X[train],
        target[train],
        eval_set=(X[validation], target[validation]),
        early_stopping_rounds=80,
    )
    return model


def evaluate_relevance_model(model, dataset, target_precision=None):
    target_precision = config.TARGET_PRECISION if target_precision is None else target_precision
    X, target, related, split = (
        dataset["X"], dataset["target"], dataset["related"], dataset["split"]
    )
    train = split == 0
    validation = split == 1
    test = split == 2
    scores = model.predict(X).astype(np.float32)
    choice = select_threshold(related[validation], scores[validation], target_precision)
    threshold = choice["threshold"]
    parts = {"train": train, "validation": validation, "test": test, "all": np.ones(len(X), dtype=bool)}
    metrics = {
        name: classification_metrics(related[mask], scores[mask], threshold)
        for name, mask in parts.items()
    }
    for name, mask in parts.items():
        metrics[name]["rmse_auto"] = float(
            np.sqrt(np.mean((scores[mask] - target[mask]) ** 2))
        )
        metrics[name]["mae_auto"] = float(mean_absolute_error(target[mask], scores[mask]))
    curve = threshold_curve(related[validation], scores[validation])
    importance = model.get_feature_importance()
    return {
        "scores": scores,
        "threshold": threshold,
        "choice": choice,
        "metrics": metrics,
        "curve": curve,
        "importance": dict(zip(PAIR_FEATURE_NAMES, importance)),
        "tree_count": int(model.tree_count_),
        "train_sizes": {
            "train": int(train.sum()),
            "validation": int(validation.sum()),
            "test": int(test.sum()),
        },
    }


def score_union(model, builder, union, batch=250_000):
    total = len(union.anchor)
    scores = np.empty(total, dtype=np.float32)
    for start in range(0, total, batch):
        stop = min(start + batch, total)
        features = builder.frame(union.anchor[start:stop], union.cand[start:stop])
        scores[start:stop] = model.predict(features).astype(np.float32)
    return scores


def run_stage(builder, union, cache_dir=None, size=400_000, target_precision=None, seed=None):
    """Полная стадия релевантности с кэшированием модели и скоров."""
    cache_dir = cache_dir or config.CACHE_DIR
    dataset = prepare_relevance_dataset(
        builder, union, size=size, seed=seed, cache=cache_dir / "relevance_dataset.npz"
    )
    model_path = cache_dir / "relevance_model.cbm"
    scores_path = cache_dir / "relevance_scores.npy"
    if model_path.exists() and scores_path.exists():
        model = CatBoostRegressor()
        model.load_model(str(model_path))
        union_scores = np.load(scores_path)
    else:
        model = fit_relevance_model(dataset, seed=seed)
        model.save_model(str(model_path))
        union_scores = score_union(model, builder, union)
        np.save(scores_path, union_scores)
    result = evaluate_relevance_model(model, dataset, target_precision=target_precision)
    result["model"] = model
    result["dataset"] = dataset
    result["union_scores"] = union_scores
    return result


class FilteredLists:
    """Списки после порога релевантности: хранение по опорному объекту."""

    def __init__(
        self,
        anchor,
        cand,
        rel,
        attr=None,
        mask=None,
        n_sources=None,
        best_rank=None,
        tfidf_cos=None,
        lsa_cos=None,
        als_cos=None,
        sasrec_cos=None,
        catalog_size=None,
    ):
        self.anchor = anchor.astype(np.int32)
        self.cand = cand.astype(np.int32)
        self.rel = rel.astype(np.float32)
        self.attr = attr.astype(np.float32) if attr is not None else None
        self.mask = mask.astype(np.uint8) if mask is not None else None
        self.n_sources = n_sources.astype(np.uint8) if n_sources is not None else None
        self.best_rank = best_rank.astype(np.uint8) if best_rank is not None else None
        self.tfidf_cos = tfidf_cos.astype(np.float32) if tfidf_cos is not None else None
        self.lsa_cos = lsa_cos.astype(np.float32) if lsa_cos is not None else None
        self.als_cos = als_cos.astype(np.float32) if als_cos is not None else None
        self.sasrec_cos = sasrec_cos.astype(np.float32) if sasrec_cos is not None else None
        self.catalog_size = int(catalog_size)
        self.keys = self.anchor.astype(np.int64) * self.catalog_size + self.cand
        self.anchor_ptr = np.zeros(self.catalog_size + 1, dtype=np.int64)
        counts = np.bincount(self.anchor, minlength=self.catalog_size)
        self.anchor_ptr[1:] = np.cumsum(counts)

    def lengths(self):
        return np.diff(self.anchor_ptr)

    def lookup(self, keys):
        positions = np.searchsorted(self.keys, keys)
        clipped = np.clip(positions, 0, len(self.keys) - 1)
        found = (positions < len(self.keys)) & (self.keys[clipped] == keys)
        return np.where(found, positions, -1)

    def slice_for(self, anchor):
        return slice(self.anchor_ptr[anchor], self.anchor_ptr[anchor + 1])

    def save(self, path):
        np.savez_compressed(
            path,
            anchor=self.anchor,
            cand=self.cand,
            rel=self.rel,
            attr=self.attr if self.attr is not None else np.zeros(0, dtype=np.float32),
            mask=self.mask if self.mask is not None else np.zeros(0, dtype=np.uint8),
            n_sources=self.n_sources if self.n_sources is not None else np.zeros(0, dtype=np.uint8),
            best_rank=self.best_rank if self.best_rank is not None else np.zeros(0, dtype=np.uint8),
            tfidf_cos=self.tfidf_cos if self.tfidf_cos is not None else np.zeros(0, dtype=np.float32),
            lsa_cos=self.lsa_cos if self.lsa_cos is not None else np.zeros(0, dtype=np.float32),
            als_cos=self.als_cos if self.als_cos is not None else np.zeros(0, dtype=np.float32),
            sasrec_cos=self.sasrec_cos if self.sasrec_cos is not None else np.zeros(0, dtype=np.float32),
            catalog_size=np.asarray([self.catalog_size]),
        )

    @classmethod
    def load(cls, path):
        loaded = np.load(path)

        def optional(name, dtype):
            value = loaded[name]
            if len(value) == 0:
                return None
            return value.astype(dtype) if dtype is not None else value

        return cls(
            anchor=loaded["anchor"],
            cand=loaded["cand"],
            rel=loaded["rel"],
            attr=optional("attr", np.float32),
            mask=optional("mask", np.uint8),
            n_sources=optional("n_sources", np.uint8),
            best_rank=optional("best_rank", np.uint8),
            tfidf_cos=optional("tfidf_cos", np.float32),
            lsa_cos=optional("lsa_cos", np.float32),
            als_cos=optional("als_cos", np.float32),
            sasrec_cos=optional("sasrec_cos", np.float32),
            catalog_size=int(loaded["catalog_size"][0]),
        )


def apply_filter(union, rel_score, builder, threshold):
    keep = rel_score >= threshold
    anchor = union.anchor[keep]
    cand = union.cand[keep]
    cosines = builder.frame(anchor, cand)
    names = PAIR_FEATURE_NAMES
    return FilteredLists(
        anchor=anchor,
        cand=cand,
        rel=rel_score[keep],
        mask=union.mask[keep],
        n_sources=union.n_sources[keep],
        best_rank=union.best_rank[keep],
        tfidf_cos=cosines[:, names.index("tfidf_cos")],
        lsa_cos=cosines[:, names.index("lsa_cos")],
        als_cos=cosines[:, names.index("als_cos")],
        sasrec_cos=cosines[:, names.index("sasrec_cos")],
        catalog_size=union.catalog_size,
    )
