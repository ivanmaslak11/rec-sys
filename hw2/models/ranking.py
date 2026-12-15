from itertools import islice

import numpy as np
import pandas as pd
from catboost import CatBoostRanker


FEATURES = ["anchors", "relevance", "als_cos", "title_cos", "candidate_likes",
            "candidate_like_rate"]


def user_candidates(pairs):
    # Одна строка на пользователя и статью, даже если она нашлась в нескольких списках.
    return pairs.groupby(["userId", "itemId"], as_index=False).agg(
        anchors=("anchorId", "size"),
        relevance=("relevance", "sum"),
        attractiveness=("attractiveness", "sum"),
        als_cos=("als_cos", "max"),
        title_cos=("title_cos", "max"),
        candidate_likes=("candidate_likes", "first"),
        candidate_like_rate=("candidate_like_rate", "first"),
    )


def train_ranker(train_pairs, links, seed):
    pairs = train_pairs.join(links.drop(columns=["anchorId", "itemId"]), on="pair")
    labels = train_pairs[["userId", "itemId", "rating"]].drop_duplicates()
    data = user_candidates(pairs).merge(labels, on=["userId", "itemId"])
    data = data.sort_values("userId")

    # Балл аттрактивности обучен на тех же оценках, поэтому его нет в FEATURES.
    model = CatBoostRanker(
        loss_function="PairLogit", iterations=150, depth=6,
        learning_rate=0.08, random_seed=seed, thread_count=4,
        verbose=False, allow_writing_files=False,
    )
    model.fit(data[FEATURES], data["rating"], group_id=data.groupby("userId").ngroup())
    return model


def recommend(train, links, model, k=10, batch_size=1000):
    popularity = train.groupby("itemId")["rating"].sum()
    popular = popularity.sort_values(ascending=False, kind="stable").index.tolist()
    top = {"popular": {}, "relevance": {}, "attractiveness": {}, "ranker": {}}

    # Обрабатываем по 1000 пользователей, чтобы не хранить все списки в памяти.
    user_number = train.groupby("userId", sort=False).ngroup()
    for _, known in train.groupby(user_number // batch_size):

        for user, items in known.groupby("userId")["itemId"]:
            seen = set(items)
            unseen = (item for item in popular if item not in seen)
            top["popular"][user] = list(islice(unseen, k))

        anchors = known.loc[known["rating"] == 1, ["userId", "itemId"]]
        anchors = anchors.rename(columns={"itemId": "anchorId"})
        candidates = user_candidates(anchors.merge(links, on="anchorId"))

        # Убираем и положительные, и отрицательные оценки из истории.
        candidates = candidates.merge(known, on=["userId", "itemId"], how="left")
        candidates = candidates[candidates["rating"].isna()].copy()
        if candidates.empty:
            continue
        candidates["ranker"] = model.predict(candidates[FEATURES])

        for user, group in candidates.groupby("userId"):
            items = group["itemId"].to_numpy()
            for score in ["relevance", "attractiveness", "ranker"]:
                order = np.argsort(-group[score].to_numpy(), kind="stable")
                top[score][user] = items[order[:k]].tolist()

    # Короткие списки дополняем популярными статьями без повторов.
    for score in ["relevance", "attractiveness", "ranker"]:
        for user, fallback in top["popular"].items():
            recs = top[score].get(user, [])
            if len(recs) < k:
                top[score][user] = (recs + [i for i in fallback if i not in recs])[:k]
    return top


def test_targets(test, train, catalog):
    catalog = set(catalog)
    active = set(train.loc[train["rating"] == 1, "userId"])
    positives = {}
    for user, ratings in zip(test["userId"], test["testRatings"]):
        positives[user] = {int(item) for item, rating in ratings.items() if rating == 1}

    targets = {}
    for user, seen in train.groupby("userId")["itemId"]:
        if user in active:
            new = (positives.get(user, set()) & catalog).difference(seen)
            if new:
                targets[user] = new

    total = sum(map(len, positives.values()))
    kept = sum(map(len, targets.values()))
    print("Пользователей в оценке:", len(targets), "Исключено:", len(positives) - len(targets))
    print("Целевых пар в оценке:", kept, "Исключено:", total - kept)
    return targets


def evaluate(recommendations, targets, k=10):
    discounts = 1 / np.log2(np.arange(2, k + 2))
    ndcg, recall = [], []

    for user, liked in targets.items():
        hits = [item in liked for item in recommendations[user][:k]]
        dcg = sum(hit * weight for hit, weight in zip(hits, discounts))
        ideal = discounts[:len(liked)].sum()
        ndcg.append(dcg / ideal)
        recall.append(sum(hits) / len(liked))

    return {f"NDCG@{k}": np.mean(ndcg), f"Recall@{k}": np.mean(recall)}
