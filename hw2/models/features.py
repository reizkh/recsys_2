"""Текстовые представления объектов, статистики популярности и парные признаки."""

import joblib
import numpy as np
import polars as pl
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config


def _normalize_rows(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class TextRepresentations:
    """TF-IDF по полному тексту и заголовку, а также LSA-эмбеддинги текста."""

    def __init__(self, catalog, cache_dir=None):
        cache_dir = cache_dir or config.CACHE_DIR
        path = cache_dir / "text_repr.joblib"
        if path.exists():
            loaded = joblib.load(path)
            self.full_vectorizer = loaded["full_vectorizer"]
            self.title_vectorizer = loaded["title_vectorizer"]
            self.full = loaded["full"]
            self.title = loaded["title"]
            self.lsa = loaded["lsa"]
            return
        documents = (
            catalog["title"].fill_null("") + " " + catalog["content"].fill_null("")
        ).to_list()
        titles = catalog["title"].fill_null("").to_list()
        self.full_vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\b\w\w+\b",
            min_df=5,
            max_features=300_000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.full = self.full_vectorizer.fit_transform(documents).tocsr()
        self.title_vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\b\w\w+\b",
            min_df=2,
            max_features=100_000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.title = self.title_vectorizer.fit_transform(titles).tocsr()
        svd = TruncatedSVD(n_components=config.LSA_DIM, random_state=config.SEED, n_iter=5)
        lsa = svd.fit_transform(self.full).astype(np.float32)
        self.lsa = _normalize_rows(lsa)
        joblib.dump(
            {
                "full_vectorizer": self.full_vectorizer,
                "title_vectorizer": self.title_vectorizer,
                "full": self.full,
                "title": self.title,
                "lsa": self.lsa,
            },
            path,
            compress=3,
        )


def build_item_statistics(data):
    """Популярность и доля позитивных оценок объекта на снимке истории."""
    catalog_size = int(data["catalog_size"][0])
    keep = data["split"] == 0
    items = data["item_idx"][keep]
    ratings = data["rating"][keep]
    interactions = np.bincount(items, minlength=catalog_size).astype(np.int64)
    positives = np.bincount(items, weights=ratings, minlength=catalog_size).astype(np.int64)
    users = np.zeros(catalog_size, dtype=np.int64)
    np.add.at(users, items, 1)
    prior = float(ratings.mean())
    smoothing = 20.0
    pos_rate = (positives + smoothing * prior) / (interactions + smoothing)
    return {
        "interactions": interactions,
        "users": users,
        "positives": positives,
        "pos_rate": pos_rate.astype(np.float32),
        "prior": prior,
    }


def cosine_pairs_sparse(matrix, left, right, chunk=50_000):
    left = np.asarray(left, dtype=np.int64)
    right = np.asarray(right, dtype=np.int64)
    output = np.empty(len(left), dtype=np.float32)
    for start in range(0, len(left), chunk):
        stop = min(start + chunk, len(left))
        product = matrix[left[start:stop]].multiply(matrix[right[start:stop]])
        output[start:stop] = np.asarray(product.sum(axis=1)).ravel()
    return output


def cosine_pairs_dense(vectors, left, right, chunk=100_000):
    left = np.asarray(left, dtype=np.int64)
    right = np.asarray(right, dtype=np.int64)
    output = np.empty(len(left), dtype=np.float32)
    for start in range(0, len(left), chunk):
        stop = min(start + chunk, len(left))
        output[start:stop] = np.einsum(
            "ij,ij->i", vectors[left[start:stop]], vectors[right[start:stop]]
        )
    return output


PAIR_FEATURE_NAMES = [
    "tfidf_cos",
    "title_cos",
    "lsa_cos",
    "als_cos",
    "sasrec_cos",
    "anchor_log_inter",
    "anchor_pos_rate",
    "cand_log_users",
    "cand_log_inter",
    "cand_pos_rate",
    "n_sources",
    "best_rank",
    "best_source_score",
    "src_als",
    "src_sasrec",
    "src_lexical",
    "src_lsa",
]


class PairFeatureBuilder:
    """Считает признаки для пар (опорный объект, кандидат) батчами."""

    def __init__(self, text, stats, als_vectors=None, sasrec_vectors=None, union=None):
        self.text = text
        self.stats = stats
        self.als_vectors = als_vectors
        self.sasrec_vectors = sasrec_vectors
        self.union = union
        self.catalog_size = len(stats["interactions"])

    def _source_columns(self, left, right):
        n = len(left)
        mask = np.zeros(n, dtype=np.uint8)
        n_sources = np.zeros(n, dtype=np.float32)
        best_rank = np.zeros(n, dtype=np.float32)
        best_score = np.zeros(n, dtype=np.float32)
        if self.union is None:
            return mask, n_sources, best_rank, best_score
        keys = left.astype(np.int64) * self.catalog_size + right
        position = self.union.lookup(keys)
        known = position >= 0
        if known.any():
            found = position[known]
            mask[known] = self.union.mask[found]
            n_sources[known] = self.union.n_sources[found]
            best_rank[known] = self.union.best_rank[found]
            best_score[known] = self.union.best_score[found]
        return mask, n_sources, best_rank, best_score

    def frame(self, left, right, chunk=100_000):
        """Матрица признаков float32 [n, 17]; source-колонки нули вне union."""
        left = np.asarray(left, dtype=np.int64)
        right = np.asarray(right, dtype=np.int64)
        n = len(left)
        columns = {name: np.empty(n, dtype=np.float32) for name in PAIR_FEATURE_NAMES}
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            a, b = left[start:stop], right[start:stop]
            columns["tfidf_cos"][start:stop] = cosine_pairs_sparse(self.text.full, a, b, chunk)
            columns["title_cos"][start:stop] = cosine_pairs_sparse(self.text.title, a, b, chunk)
            columns["lsa_cos"][start:stop] = cosine_pairs_dense(self.text.lsa, a, b, chunk)
            if self.als_vectors is not None:
                columns["als_cos"][start:stop] = cosine_pairs_dense(self.als_vectors, a, b, chunk)
            else:
                columns["als_cos"][start:stop] = 0.0
            if self.sasrec_vectors is not None:
                columns["sasrec_cos"][start:stop] = cosine_pairs_dense(self.sasrec_vectors, a, b, chunk)
            else:
                columns["sasrec_cos"][start:stop] = 0.0
            stats = self.stats
            columns["anchor_log_inter"][start:stop] = np.log1p(stats["interactions"][a])
            columns["anchor_pos_rate"][start:stop] = stats["pos_rate"][a]
            columns["cand_log_users"][start:stop] = np.log1p(stats["users"][b])
            columns["cand_log_inter"][start:stop] = np.log1p(stats["interactions"][b])
            columns["cand_pos_rate"][start:stop] = stats["pos_rate"][b]
            mask, n_sources, best_rank, best_score = self._source_columns(a, b)
            columns["n_sources"][start:stop] = n_sources
            columns["best_rank"][start:stop] = best_rank
            columns["best_source_score"][start:stop] = best_score
            for bit, name in enumerate(config.SOURCES):
                columns[f"src_{name}"][start:stop] = ((mask >> bit) & 1).astype(np.float32)
        matrix = np.stack([columns[name] for name in PAIR_FEATURE_NAMES], axis=1)
        return np.ascontiguousarray(matrix, dtype=np.float32)
