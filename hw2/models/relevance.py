import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer


def pair_cosine(vectors, pairs, batch_size=10000):
    # Векторы нормированы. Считаем сходство только внутри пар из i2i.
    similarity = np.empty(len(pairs), dtype=np.float32)
    for start in range(0, len(pairs), batch_size):
        batch = slice(start, start + batch_size)
        left = vectors[pairs["source"].to_numpy()[batch]]
        right = vectors[pairs["candidate"].to_numpy()[batch]]
        if isinstance(vectors, np.ndarray):
            similarity[batch] = (left * right).sum(axis=1)
        else:
            similarity[batch] = left.multiply(right).sum(axis=1).A1

    return similarity


def text_similarity(items, pairs):
    texts = items["title"] + " " + items["content"]
    tfidf = TfidfVectorizer(min_df=5, max_df=0.2, sublinear_tf=True, dtype=np.float32)
    return pair_cosine(tfidf.fit_transform(texts), pairs)


def pair_features(pairs, als, titles, likes):
    popularity = likes.sum(axis=0).A1
    return pd.DataFrame({
        "als_cos": pair_cosine(als, pairs),
        "title_cos": pair_cosine(titles, pairs),
        "source_likes": popularity[pairs["source"]],
        "candidate_likes": popularity[pairs["candidate"]],
    })


def train_relevance(features, labels, train_mask, seed):
    model = CatBoostClassifier(
        iterations=150, depth=6, learning_rate=0.08, random_seed=seed,
        thread_count=4, verbose=False, allow_writing_files=False,
    )
    model.fit(features[train_mask], labels[train_mask])
    return model
