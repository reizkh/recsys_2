"""Построение i2i-списков: ALS, SASRec, лексический TF-IDF и LSA; их union."""

import numpy as np
import scipy.sparse as sp
import torch
from implicit.cpu.als import AlternatingLeastSquares
from threadpoolctl import threadpool_limits

from . import config


def _normalize(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


def train_als(data, cache=None):
    cache = cache or (config.CACHE_DIR / "als.npz")
    if cache.exists():
        loaded = np.load(cache)
        return {key: loaded[key] for key in loaded.files}
    positives = (data["rating"] == 1).astype(np.float32)
    keep = data["split"] == 0
    users = data["user_idx"][keep]
    items = data["item_idx"][keep]
    values = positives[keep]
    shape = (len(data["user_id"]), int(data["catalog_size"][0]))
    matrix = sp.csr_matrix((values, (users, items)), shape=shape)
    model = AlternatingLeastSquares(
        factors=config.ALS_FACTORS,
        regularization=config.ALS_REGULARIZATION,
        iterations=config.ALS_ITERATIONS,
        random_state=config.SEED,
        num_threads=12,
    )
    with threadpool_limits(limits=1, user_api="blas"):
        model.fit(matrix, show_progress=False)
    factors = _normalize(np.asarray(model.item_factors))
    allowed = np.zeros(shape[1], dtype=bool)
    allowed[items[values > 0]] = True
    result = {"factors": factors, "allowed_mask": allowed}
    np.savez(cache, **result)
    return result


def topk_dense(anchor_vectors, catalog_vectors, allowed_mask, k, batch=256):
    """Top-k косинусных соседей среди разрешённых объектов каталога.

    Строки anchor_vectors соответствуют идентификаторам объектов каталога.
    """
    n_anchors = len(anchor_vectors)
    catalog_size = len(catalog_vectors)
    candidates = np.full((n_anchors, k), -1, dtype=np.int32)
    scores = np.full((n_anchors, k), -np.inf, dtype=np.float32)
    allowed_indices = np.flatnonzero(allowed_mask)
    catalog_allowed = catalog_vectors[allowed_indices].T
    for start in range(0, n_anchors, batch):
        stop = min(start + batch, n_anchors)
        block = anchor_vectors[start:stop] @ catalog_allowed
        rows = np.arange(stop - start)
        present = allowed_mask[np.minimum(np.arange(start, stop), catalog_size - 1)]
        present &= np.arange(start, stop) < catalog_size
        if present.any():
            own = np.searchsorted(allowed_indices, np.arange(start, stop))
            own = np.clip(own, 0, len(allowed_indices) - 1)
            block[rows[present], own[present]] = -np.inf
        width = block.shape[1]
        take = min(k, width)
        values, top = torch.topk(torch.from_numpy(block), take, dim=1)
        values = values.numpy()
        top = top.numpy()
        finite = np.isfinite(values)
        top = np.where(finite, top, 0)
        values = np.where(finite, values, -np.inf)
        candidates[start:stop, :take] = np.where(
            finite, allowed_indices[top], -1
        ).astype(np.int32)
        scores[start:stop, :take] = values.astype(np.float32)
    return candidates, scores


def _topk_sparse_chunk(matrix, transposed, anchors, k, batch=128):
    n_anchors = len(anchors)
    candidates = np.full((n_anchors, k), -1, dtype=np.int32)
    scores = np.full((n_anchors, k), -np.inf, dtype=np.float32)
    for start in range(0, n_anchors, batch):
        stop = min(start + batch, n_anchors)
        block = (matrix[anchors[start:stop]] @ transposed).tocsr()
        block.eliminate_zeros()
        for row in range(block.shape[0]):
            anchor = anchors[start + row]
            begin, end = block.indptr[row], block.indptr[row + 1]
            columns = block.indices[begin:end]
            values = block.data[begin:end]
            if len(columns) == 0:
                continue
            values[columns == anchor] = -np.inf
            if len(values) > k:
                top = np.argpartition(-values, k - 1)[:k]
            else:
                top = np.arange(len(values))
            order = np.argsort(-values[top])
            top = top[order]
            valid = np.isfinite(values[top])
            count = int(valid.sum())
            candidates[start + row, :count] = columns[top[valid]].astype(np.int32)
            scores[start + row, :count] = values[top[valid]].astype(np.float32)
    return candidates, scores


_SPARSE_SHARED = {}


def _sparse_worker(bounds):
    lo, hi = bounds
    return _topk_sparse_chunk(
        _SPARSE_SHARED["matrix"],
        _SPARSE_SHARED["transposed"],
        _SPARSE_SHARED["anchors"][lo:hi],
        _SPARSE_SHARED["k"],
    )


def topk_sparse(matrix, anchors, k, batch=128, workers=6):
    """Top-k косинусных соседей по разреженному TF-IDF (без пар «объект — сам собой»)."""
    anchors = np.asarray(anchors, dtype=np.int64)
    transposed = matrix.T.tocsc()
    if workers <= 1 or len(anchors) < 4096:
        return _topk_sparse_chunk(matrix, transposed, anchors, k, batch=batch)
    import multiprocessing as mp

    chunk_size = 4096
    bounds = [(lo, min(lo + chunk_size, len(anchors))) for lo in range(0, len(anchors), chunk_size)]
    _SPARSE_SHARED.update({"matrix": matrix, "transposed": transposed, "anchors": anchors, "k": k})
    context = mp.get_context("fork")
    try:
        with context.Pool(processes=workers) as pool:
            results = pool.map(_sparse_worker, bounds)
    finally:
        _SPARSE_SHARED.clear()
    candidates = np.concatenate([result[0] for result in results])
    scores = np.concatenate([result[1] for result in results])
    return candidates, scores


def build_sources(data, text, als, sasrec, k=None, cache_dir=None):
    """Возвращает top-k соседей по каждому источнику для всех объектов каталога."""
    k = k or config.K_PER_SOURCE
    cache_dir = cache_dir or config.CACHE_DIR
    catalog_size = int(data["catalog_size"][0])
    anchors = np.arange(catalog_size, dtype=np.int64)
    result = {}
    settings = {
        "als": lambda: topk_dense(als["factors"], als["factors"], als["allowed_mask"], k),
        "sasrec": lambda: topk_dense(
            sasrec["embeddings"], sasrec["embeddings"], sasrec["allowed_mask"], k
        ),
        "lexical": lambda: topk_sparse(text.full, anchors, k),
        "lsa": lambda: topk_dense(text.lsa, text.lsa, np.ones(catalog_size, dtype=bool), k),
    }
    for name in config.SOURCES:
        path = cache_dir / f"source_{name}.npz"
        if path.exists():
            loaded = np.load(path)
            result[name] = (loaded["candidates"], loaded["scores"])
        else:
            candidates, scores = settings[name]()
            np.savez(path, candidates=candidates, scores=scores)
            result[name] = (candidates, scores)
    return result


class UnionLists:
    """Union i2i-списков всех источников: уникальные пары (opornый, кандидат)."""

    def __init__(self, anchor, cand, mask, n_sources, best_rank, best_score):
        self.anchor = anchor.astype(np.int32)
        self.cand = cand.astype(np.int32)
        self.mask = mask.astype(np.uint8)
        self.n_sources = n_sources.astype(np.uint8)
        self.best_rank = best_rank.astype(np.uint8)
        self.best_score = best_score.astype(np.float32)
        self.catalog_size = int(max(self.anchor.max(), self.cand.max())) + 1 if len(self.anchor) else 0
        self.keys = self.anchor.astype(np.int64) * self.catalog_size + self.cand
        self.anchor_ptr = np.zeros(self.catalog_size + 1, dtype=np.int64)
        counts = np.bincount(self.anchor, minlength=self.catalog_size)
        self.anchor_ptr[1:] = np.cumsum(counts)

    def lookup(self, keys):
        positions = np.searchsorted(self.keys, keys)
        clipped = np.clip(positions, 0, len(self.keys) - 1)
        found = (positions < len(self.keys)) & (self.keys[clipped] == keys)
        return np.where(found, positions, -1)

    def save(self, path):
        np.savez(
            path,
            anchor=self.anchor,
            cand=self.cand,
            mask=self.mask,
            n_sources=self.n_sources,
            best_rank=self.best_rank,
            best_score=self.best_score,
            catalog_size=np.asarray([self.catalog_size]),
        )

    @classmethod
    def load(cls, path):
        loaded = np.load(path)
        instance = cls(
            loaded["anchor"], loaded["cand"], loaded["mask"],
            loaded["n_sources"], loaded["best_rank"], loaded["best_score"],
        )
        return instance


def build_union(sources, catalog_size, k=None, chunk=256):
    k = k or config.K_PER_SOURCE
    anchors_all, cands_all, masks_all = [], [], []
    ranks_all, scores_all = [], []
    for start in range(0, catalog_size, chunk):
        stop = min(start + chunk, catalog_size)
        width = stop - start
        anchor_block, cand_block, mask_block, rank_block, score_block = [], [], [], [], []
        for bit, name in enumerate(config.SOURCES):
            candidates, scores = sources[name]
            block_c = candidates[start:stop]
            block_s = scores[start:stop]
            valid = block_c >= 0
            rows, cols = np.nonzero(valid)
            anchor_block.append(rows.astype(np.int32) + start)
            cand_block.append(block_c[rows, cols].astype(np.int32))
            mask_block.append(np.full(len(rows), 1 << bit, dtype=np.uint8))
            rank_block.append((cols + 1).astype(np.uint8))
            score_block.append(block_s[rows, cols].astype(np.float32))
        anchor = np.concatenate(anchor_block)
        cand = np.concatenate(cand_block)
        mask = np.concatenate(mask_block)
        rank = np.concatenate(rank_block)
        score = np.concatenate(score_block)
        keys = anchor.astype(np.int64) * int(catalog_size) + cand
        order = np.lexsort((cand, anchor))
        keys, anchor, cand, mask, rank, score = (
            keys[order], anchor[order], cand[order], mask[order], rank[order], score[order]
        )
        boundaries = np.flatnonzero(np.concatenate(([True], keys[1:] != keys[:-1])))
        starts = boundaries
        reduced_mask = np.bitwise_or.reduceat(mask, starts)
        reduced_rank = np.minimum.reduceat(rank, starts)
        reduced_score = np.maximum.reduceat(score, starts)
        anchors_all.append(anchor[starts])
        cands_all.append(cand[starts])
        masks_all.append(reduced_mask)
        ranks_all.append(reduced_rank)
        scores_all.append(reduced_score)
    anchor = np.concatenate(anchors_all)
    cand = np.concatenate(cands_all)
    mask = np.concatenate(masks_all)
    best_rank = np.concatenate(ranks_all)
    best_score = np.concatenate(scores_all)
    n_sources = np.unpackbits(mask[:, None], axis=1).sum(axis=1).astype(np.uint8)
    return UnionLists(anchor, cand, mask, n_sources, best_rank, best_score)
