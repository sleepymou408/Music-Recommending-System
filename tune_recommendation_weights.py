"""网格搜索 genre_weight 与 favorite_weight。

代理指标：流派命中率@K（Top-K 中与种子流派有交集的比例）。

由于仓库内没有真实用户收藏，调参时为每首种子构造“伪收藏”：
从与种子有流派交集的歌曲中随机抽样若干首，仅用于评估 f 的效果。

用法（在项目目录下）：

    python tune_recommendation_weights.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import data_preprocessor as dp
import music_recommender as mr
import recommender_utils as ru

# 调参阶段用较少特征，加快全库距离计算。
DEFAULT_FEATURES = ["energy", "danceability", "valence", "tempo"]


def genre_hit_at_k(seed_genres, recommended: pd.DataFrame) -> float:
    """推荐列表里，与种子流派有交集的歌曲占比。"""
    seed_set = ru.coerce_genres(seed_genres)
    if recommended.empty or not seed_set:
        return 0.0

    hits = sum(
        1
        for genres in recommended["track_genre"]
        if seed_set & ru.coerce_genres(genres)
    )
    return hits / len(recommended)


def build_pseudo_favorites(
    data: pd.DataFrame,
    seed: pd.Series,
    n_favorites: int = 5,
    random_state: int | None = None,
) -> pd.DataFrame:
    """从与种子有流派交集的歌曲中抽样，模拟用户喜爱列表。"""
    seed_genres = ru.coerce_genres(seed.get("track_genre"))
    seed_id = str(seed["track_id"])
    pool = data.loc[data["track_id"] != seed_id]
    if pool.empty:
        raise ValueError("无法为种子构造伪收藏：曲库中没有其他歌曲")

    if seed_genres:
        # 先抽样再过滤，避免对全库逐行扫描。
        probe_size = min(len(pool), max(n_favorites * 50, 300))
        probe = pool.sample(n=probe_size, random_state=random_state)
        matched = probe.loc[
            probe["track_genre"].map(
                lambda genres: bool(seed_genres & ru.coerce_genres(genres))
            )
        ]
        if not matched.empty:
            return matched.sample(
                n=min(n_favorites, len(matched)),
                random_state=random_state,
            ).reset_index(drop=True)

    return pool.sample(
        n=min(n_favorites, len(pool)),
        random_state=random_state,
    ).reset_index(drop=True)


def evaluate_weights(
    catalog: pd.DataFrame | mr.RecommendationIndex,
    seeds: pd.DataFrame,
    favorites_by_seed: dict[str, pd.DataFrame],
    genre_weight: float,
    favorite_weight: float,
    top_n: int = 30,
    features=None,
) -> float:
    """在一批种子上返回平均流派命中率@top_n。"""
    scores = []
    for _, seed in seeds.iterrows():
        seed_id = str(seed["track_id"])
        recs = mr.recommend_similar_songs(
            catalog,
            seed,
            top_n=top_n,
            features=features,
            genre_weight=genre_weight,
            favorites=favorites_by_seed[seed_id],
            favorite_weight=favorite_weight,
        )
        scores.append(genre_hit_at_k(seed["track_genre"], recs))
    return float(np.mean(scores))


def grid_search_weights(
    data: pd.DataFrame,
    genre_weights=None,
    favorite_weights=None,
    n_seeds: int = 40,
    n_favorites: int = 5,
    top_n: int = 30,
    features=None,
    random_state: int = 42,
    verbose: bool = True,
) -> pd.DataFrame:
    """二维网格搜索 g、f（约束 g + f <= 1）。"""
    if data.empty:
        raise ValueError("data 不能为空")
    n_seeds = ru.validate_positive_integer(n_seeds, "n_seeds")
    n_favorites = ru.validate_positive_integer(n_favorites, "n_favorites")
    top_n = ru.validate_positive_integer(top_n, "top_n")

    if genre_weights is None:
        genre_weights = [0.0, 0.1, 0.15, 0.2, 0.3, 0.4]
    if favorite_weights is None:
        favorite_weights = [0.0, 0.1, 0.2, 0.3]
    if features is None:
        features = DEFAULT_FEATURES

    genre_weights = [
        ru.validate_unit_weight(weight, "genre_weight")
        for weight in genre_weights
    ]
    favorite_weights = [
        ru.validate_unit_weight(weight, "favorite_weight")
        for weight in favorite_weights
    ]

    rng = np.random.default_rng(random_state)
    seed_indices = rng.choice(
        len(data), size=min(n_seeds, len(data)), replace=False
    )
    seeds = data.iloc[seed_indices].reset_index(drop=True)
    recommendation_index = mr.build_recommendation_index(data, features)

    favorites_by_seed = {}
    for i, (_, seed) in enumerate(seeds.iterrows()):
        favorites_by_seed[str(seed["track_id"])] = build_pseudo_favorites(
            data,
            seed,
            n_favorites=n_favorites,
            random_state=random_state + i,
        )

    rows = []
    for g in genre_weights:
        for f in favorite_weights:
            if g + f > 1:
                continue
            score = evaluate_weights(
                recommendation_index,
                seeds,
                favorites_by_seed,
                genre_weight=g,
                favorite_weight=f,
                top_n=top_n,
                features=features,
            )
            rows.append(
                {
                    "genre_weight": g,
                    "favorite_weight": f,
                    "audio_weight": 1 - g - f,
                    "genre_hit_at_k": score,
                }
            )
            if verbose:
                print(
                    f"g={g:.2f}  f={f:.2f}  audio={1 - g - f:.2f}  "
                    f"流派命中率@{top_n}={score:.4f}"
                )

    return (
        pd.DataFrame(rows)
        .sort_values(
            ["genre_hit_at_k", "genre_weight", "favorite_weight"],
            ascending=[False, True, True],
        )
        .reset_index(drop=True)
    )


def main():
    dataset_path = Path(__file__).resolve().with_name("dataset.csv")
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"未找到数据集：{dataset_path}。请将 dataset.csv 放在项目目录后重试。"
        )

    print("正在预处理数据...")
    data = dp.preprocess_data(dataset_path)
    print(f"曲库歌曲数：{len(data)}")

    table = grid_search_weights(
        data,
        n_seeds=40,
        n_favorites=5,
        top_n=30,
        features=DEFAULT_FEATURES,
        random_state=42,
    )

    print("\n搜索结果（按命中率降序）：")
    print(table.to_string(index=False))

    best = table.iloc[0]
    print(
        "\n建议取值："
        f"genre_weight={best['genre_weight']}, "
        f"favorite_weight={best['favorite_weight']} "
        f"（音频权重={best['audio_weight']:.2f}，"
        f"命中率={best['genre_hit_at_k']:.4f}）"
    )

    output_path = Path(__file__).resolve().with_name(
        "weight_grid_search_result.csv"
    )
    table.to_csv(output_path, index=False)
    print(f"结果已写入：{output_path}")


if __name__ == "__main__":
    main()
