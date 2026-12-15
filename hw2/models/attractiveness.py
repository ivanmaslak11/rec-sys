import numpy as np
import pandas as pd
from catboost import CatBoostRanker


GROUP = ["userId", "anchorId"]


def rated_pairs(anchors, ratings, i2i, batch_size=2000):
    links = i2i[["anchorId", "itemId"]].reset_index(names="pair")
    users = ratings["userId"].unique()
    parts = []

    # По частям, чтобы не хранить всех кандидатов для всех пользователей.
    for start in range(0, len(users), batch_size):
        batch = users[start:start + batch_size]
        liked = anchors[anchors["userId"].isin(batch)]
        rated = ratings[ratings["userId"].isin(batch)]

        candidates = liked.merge(links, on="anchorId")
        parts.append(candidates.merge(rated, on=["userId", "itemId"]))

    return pd.concat(parts, ignore_index=True)


def train_attractiveness(examples, features, seed):
    # Для PairLogit в группе нужны и 0, и 1.
    mixed = examples.groupby(GROUP)["rating"].transform("nunique") == 2
    data = examples[mixed].sort_values(GROUP)

    model = CatBoostRanker(
        loss_function="PairLogit", iterations=150, depth=6,
        learning_rate=0.08, random_seed=seed, thread_count=4,
        verbose=False, allow_writing_files=False,
    )
    model.fit(
        features.loc[data["pair"]],
        data["rating"],
        group_id=data.groupby(GROUP).ngroup(),
    )
    return model


def dcg_at_10(data, score):
    ranked = data.sort_values([score, "itemId"], ascending=[False, True])
    position = ranked.groupby(GROUP).cumcount() + 1
    ranked["gain"] = ranked["rating"] / np.log2(position + 1)
    return ranked[position <= 10].groupby(GROUP)["gain"].sum()


def compare_rankings(data):
    ideal = dcg_at_10(data, "rating")
    positive = ideal[ideal > 0].index
    mixed = data.groupby(GROUP)["rating"].nunique() == 2

    scores = pd.DataFrame({
        "По релевантности": dcg_at_10(data, "relevance"),
        "По аттрактивности": dcg_at_10(data, "attractiveness"),
    })
    ndcg = scores.loc[positive].div(ideal.loc[positive], axis=0)

    result = pd.DataFrame({
        "Есть единица": ndcg.mean(),
        "Есть и 0, и 1": ndcg.loc[mixed].mean(),
    }).T
    result.insert(0, "Групп", [len(ndcg), mixed.sum()])
    return result
