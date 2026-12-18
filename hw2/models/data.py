"""Загрузка данных Дзена, воспроизводимая подвыборка и разбиение взаимодействий.

`user_ratings.gz` — CSV со строками userId, trainRatings, testRatings, где словари
хранятся строками. Временных меток нет, поэтому внутри пользователя фиксируем
разбиение взаимодействий по зёрну генератора: история, обучение аттрактивности,
валидация. `item_meta.gz` — каталог объектов с заголовком и текстом.
"""

import ast
import csv
import gzip
import sys
from collections import defaultdict

import numpy as np
import polars as pl

from . import config

csv.field_size_limit(sys.maxsize)


def _rows(path):
    with gzip.open(path, "rt", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        for row in reader:
            yield row


def full_user_stats(path=None):
    """Проходит весь архив и собирает построчные статистики всех пользователей."""
    path = path or (config.DATA_DIR / "user_ratings.gz")
    cache = config.CACHE_DIR / "full_user_stats.npz"
    if cache.exists():
        return dict(np.load(cache))
    user_ids, train_len, train_pos, test_len, test_pos = [], [], [], [], []
    for _, user, train, test in _rows(path):
        user_ids.append(int(user))
        tr = ast.literal_eval(train)
        te = ast.literal_eval(test)
        train_len.append(len(tr))
        train_pos.append(sum(tr.values()))
        test_len.append(len(te))
        test_pos.append(sum(te.values()))
    stats = {
        "user_id": np.asarray(user_ids, dtype=np.int64),
        "train_len": np.asarray(train_len, dtype=np.int32),
        "train_pos": np.asarray(train_pos, dtype=np.int32),
        "test_len": np.asarray(test_len, dtype=np.int32),
        "test_pos": np.asarray(test_pos, dtype=np.int32),
    }
    np.savez_compressed(cache, **stats)
    return stats


def _user_selected(user_id, modulus):
    return int(user_id) % modulus == 0


def load_catalog(path=None):
    """Каталог объектов с текстами; content обрезается для экономии памяти."""
    path = path or (config.DATA_DIR / "item_meta.gz")
    cache = config.CACHE_DIR / "item_texts.parquet"
    if cache.exists():
        return pl.read_parquet(cache)
    ids, titles, contents = [], [], []
    for _, item, title, content in _rows(path):
        ids.append(int(item))
        titles.append(title)
        contents.append(content[: config.TEXT_TRUNC])
    frame = pl.DataFrame(
        {"item_id": np.asarray(ids, dtype=np.int64), "title": titles, "content": contents}
    ).sort("item_id")
    frame.write_parquet(cache)
    return frame


def _item_index(catalog):
    ids = catalog["item_id"].to_numpy()
    index = {int(value): position for position, value in enumerate(ids)}
    return ids, index


def load_subsample(modulus=None, catalog=None):
    """Отбирает каждого modulus-го пользователя и разбивает его взаимодействия.

    Возвращает словарь массивов: user_id пользователей подвыборки, компактные
    массивы взаимодействий trainRatings с пометкой сплита и testRatings, а также
    счётчики отброшенных объектов без метаданных.
    """
    modulus = modulus or config.USER_MODULUS
    catalog = catalog if catalog is not None else load_catalog()
    ids, index = _item_index(catalog)

    rng = np.random.default_rng(config.SEED)
    user_ids, user_idx, item_idx, rating, split = [], [], [], [], []
    test_user, test_item, test_rating = [], [], []
    missing_train = missing_test = 0

    for _, user, train, test in _rows(config.DATA_DIR / "user_ratings.gz"):
        if not _user_selected(user, modulus):
            continue
        u = len(user_ids)
        user_ids.append(int(user))
        tr = ast.literal_eval(train)
        te = ast.literal_eval(test)
        order = list(tr.items())
        draws = rng.random(len(order))
        for position, (item, value) in enumerate(order):
            if int(item) not in index:
                missing_train += 1
                continue
            user_idx.append(u)
            item_idx.append(index[int(item)])
            rating.append(int(value))
            split.append(0 if draws[position] < config.HISTORY_SHARE else 1 if draws[position] < config.HISTORY_SHARE + config.TRAIN_SHARE else 2)
        for item, value in te.items():
            if int(item) not in index:
                missing_test += 1
                continue
            test_user.append(u)
            test_item.append(index[int(item)])
            test_rating.append(int(value))

    data = {
        "user_id": np.asarray(user_ids, dtype=np.int64),
        "user_idx": np.asarray(user_idx, dtype=np.int32),
        "item_idx": np.asarray(item_idx, dtype=np.int32),
        "rating": np.asarray(rating, dtype=np.uint8),
        "split": np.asarray(split, dtype=np.uint8),
        "test_user": np.asarray(test_user, dtype=np.int32),
        "test_item": np.asarray(test_item, dtype=np.int32),
        "test_rating": np.asarray(test_rating, dtype=np.uint8),
        "missing_train": np.asarray([missing_train], dtype=np.int64),
        "missing_test": np.asarray([missing_test], dtype=np.int64),
        "catalog_size": np.asarray([len(ids)], dtype=np.int64),
    }
    return data


def load_interactions():
    """Кэшированная загрузка подвыборки: пропускает уже обработанные архивы."""
    cache = config.CACHE_DIR / "subsample.npz"
    if cache.exists():
        return dict(np.load(cache))
    data = load_subsample()
    np.savez_compressed(cache, **data)
    return data


def load_item_counts(path=None):
    path = path or (config.DATA_DIR / "item_counts.csv")
    return pl.read_csv(path, schema_overrides={"itemId": pl.Int64})


def load_titles(path=None):
    """Только идентификаторы и заголовки объектов (для примеров в ноутбуке)."""
    path = path or (config.CACHE_DIR / "item_texts.parquet")
    if not path.exists():
        load_catalog()
    return pl.read_parquet(path, columns=["item_id", "title"])


def csr_from_split(data, split_value):
    """Строит разреженную матрицу пользователь-объект для одного сплита."""
    from scipy.sparse import csr_matrix

    keep = data["split"] == split_value
    users = data["user_idx"][keep]
    items = data["item_idx"][keep]
    values = np.ones(len(users), dtype=np.float32)
    shape = (len(data["user_id"]), int(data["catalog_size"][0]))
    return csr_matrix((values, (users, items)), shape=shape)
