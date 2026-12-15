import numpy as np
import pandas as pd
from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


def interactions(data, users, items):
    rows = users.get_indexer(data["userId"])
    cols = items.get_indexer(data["itemId"])
    values = np.ones(len(data), dtype=np.float32)
    return csr_matrix((values, (rows, cols)), shape=(len(users), len(items)))


def als_vectors(likes, seed):
    with threadpool_limits(limits=1, user_api="blas"):
        model = AlternatingLeastSquares(
            factors=64, iterations=10, regularization=0.05, alpha=20,
            random_state=seed, num_threads=4, use_gpu=False,
        )
        model.fit(likes, show_progress=False)
    return normalize(model.item_factors)


def title_vectors(titles, seed):
    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), min_df=5,
                            dtype=np.float32)
    matrix = tfidf.fit_transform(titles)
    size = min(64, matrix.shape[1])
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        vectors = TruncatedSVD(n_components=size, random_state=seed).fit_transform(matrix)
    return normalize(vectors)


def neighbors(vectors, k, batch_size=256):
    # Статьи без вектора пропускаем в этом индексе.
    ids = np.flatnonzero(vectors.any(axis=1))
    index = NearestNeighbors(metric="cosine").fit(vectors[ids])
    k = min(k, len(ids) - 1)

    # Ищем соседей порциями, чтобы не хранить все попарные расстояния.
    blocks = []
    for start in range(0, len(ids), batch_size):
        batch = ids[start:start + batch_size]
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            found = index.kneighbors(vectors[batch], n_neighbors=k + 1, return_distance=False)
        blocks.append(pd.DataFrame({
            "source": np.repeat(batch, k + 1),
            "candidate": ids[found.ravel()],
        }))

    pairs = pd.concat(blocks, ignore_index=True)
    pairs = pairs[pairs["source"] != pairs["candidate"]]
    return pairs.groupby("source", sort=False).head(k)


def recall_at_m(pairs, likes, seen, targets, m, batch_size=500):
    n_items = likes.shape[1]
    lists = csr_matrix(
        (pairs["relevance"], (pairs["source"], pairs["candidate"])),
        shape=(n_items, n_items),
    )

    recall = []
    for start in range(0, likes.shape[0], batch_size):
        batch = slice(start, start + batch_size)
        # Суммируем релевантность по опорным статьям и убираем уже оценённые.
        scores = likes[batch] @ lists
        scores = scores - scores.multiply(seen[batch])

        for left, right in zip(scores.indptr[:-1], scores.indptr[1:]):
            row = scores.data[left:right]
            if len(row) > m:
                row[np.argpartition(row, -m)[:-m]] = 0

        hits = scores.sign().multiply(targets[batch]).sum(axis=1).A1
        recall.extend(hits / targets[batch].sum(axis=1).A1)

    return np.mean(recall)
