"""基于音频特征与流派相似度的相似歌曲推荐。"""

from pathlib import Path

import numpy as np
import pandas as pd

import data_preprocessor as dp
import search_service as ss
from recommender_utils import (
    RECOMMENDATION_FACTORS,
    SEARCH_COLUMNS,
    build_score_filter_mask,
    coerce_favorites,
    coerce_genres,
    coerce_seed,
    normalize_features,
    normalize_genre_filter,
    normalize_keyword,
    print_results,
    validate_min_popularity,
    validate_positive_integer,
    validate_unique_tracks,
    validate_unit_weight,
)


# 兼容旧导入路径。
print_search_results = print_results
prepare_search_base = ss.prepare_search_base
search = ss.search
search_by_artist = ss.search_by_artist
search_by_id = ss.search_by_id
search_by_track_name = ss.search_by_track_name


def _genre_similarity(seed_genres, candidate_genres):
    """计算两个流派集合的 Jaccard 相似度。"""
    seed_set = coerce_genres(seed_genres)
    candidate_set = coerce_genres(candidate_genres)
    union = seed_set | candidate_set
    if not union:
        return 0.0
    return len(seed_set & candidate_set) / len(union)


def recommend_similar_songs(
    df,
    seed,
    top_n=30,
    features=None,
    exclude_same_title=True,
    genre_weight=0.3,
    favorites=None,
    favorite_weight=0.2,
    genres=None,
    exclude_explicit=False,
    min_popularity=None,
):
    """根据音频特征、流派与可选的用户喜爱画像推荐相似歌曲（Top-N）。

    seed 可以是 track_id、Series 或单行 DataFrame。
    favorites 为用户喜爱歌曲表（可多行）；favorite_weight 为 0 或无收藏时不启用。

    筛选参数（genres / exclude_explicit / min_popularity）：
    不满足条件的候选歌匹配度会被置为 0，不再进入最终 Top-N。

    最终匹配度：

        GRADE = I(filter) * ((1 - g - f) * S_audio + g * S_genre + f * S_favorite)

    其中 S_favorite 为候选歌与各喜爱歌的
    (音频相似度 + 流派 Jaccard) / 2 的均值。
    """
    top_n = validate_positive_integer(top_n, "top_n")
    genre_weight = validate_unit_weight(genre_weight, "genre_weight")
    favorite_weight = validate_unit_weight(favorite_weight, "favorite_weight")
    if genre_weight + favorite_weight > 1:
        raise ValueError("genre_weight + favorite_weight 不能大于 1")
    if not isinstance(exclude_same_title, bool):
        raise TypeError("exclude_same_title 必须是布尔值")

    allowed_genres = normalize_genre_filter(genres)
    min_popularity = validate_min_popularity(min_popularity)
    filters_enabled = (
        allowed_genres is not None
        or exclude_explicit
        or min_popularity is not None
    )

    features = normalize_features(features, RECOMMENDATION_FACTORS)
    required_columns = set(SEARCH_COLUMNS) | set(features)
    if exclude_explicit:
        required_columns.add("explicit")
    validate_unique_tracks(df, required_columns)

    seed = coerce_seed(seed, df)
    favorite_rows = coerce_favorites(favorites, features)
    if favorite_rows is None or favorite_weight == 0:
        favorite_weight = 0.0
        favorite_rows = None

    missing_seed_features = [
        feature
        for feature in features
        if feature not in seed.index or pd.isna(seed[feature])
    ]
    if missing_seed_features:
        raise ValueError(
            f"种子歌曲缺少推荐特征：{missing_seed_features}"
        )

    try:
        seed_vector = np.asarray(
            [seed[feature] for feature in features], dtype=float
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("种子歌曲的推荐特征必须是数值") from exc
    if not np.isfinite(seed_vector).all():
        raise ValueError("种子歌曲的推荐特征包含无效数值")

    pool = df.dropna(subset=features).reset_index(drop=True).copy()
    try:
        feature_matrix = pool[features].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("推荐特征必须是数值") from exc

    finite_rows = np.isfinite(feature_matrix).all(axis=1)
    if not finite_rows.all():
        pool = pool.loc[finite_rows].reset_index(drop=True)
        feature_matrix = feature_matrix[finite_rows]

    if pool.empty:
        raise ValueError("有效推荐池为空，无法计算相似度")

    mean = feature_matrix.mean(axis=0)
    std = feature_matrix.std(axis=0)
    std[np.isclose(std, 0)] = 1.0
    standardized = (feature_matrix - mean) / std
    seed_z = (seed_vector - mean) / std

    differences = standardized - seed_z
    distances = np.sqrt((differences ** 2).mean(axis=1))
    if not np.isfinite(distances).all():
        raise ValueError("距离计算产生了无效数值，请检查特征")

    result_columns = list(SEARCH_COLUMNS)
    if exclude_explicit:
        result_columns = list(dict.fromkeys([*SEARCH_COLUMNS, "explicit"]))
    result = pool.loc[:, result_columns].copy()
    result["_distance"] = distances
    result["_pool_index"] = np.arange(len(pool))

    seed_track_id = ""
    if "track_id" in seed.index and pd.notna(seed["track_id"]):
        seed_track_id = str(seed["track_id"]).strip()
    if seed_track_id:
        result = result.loc[result["track_id"] != seed_track_id].copy()

    if favorite_rows is not None and "track_id" in favorite_rows.columns:
        liked_ids = {
            str(track_id).strip()
            for track_id in favorite_rows["track_id"]
            if pd.notna(track_id) and str(track_id).strip()
        }
        if liked_ids:
            result = result.loc[~result["track_id"].isin(liked_ids)].copy()

    if (
        exclude_same_title
        and "track_name" in seed.index
        and "artists" in seed.index
    ):
        seed_title = normalize_keyword(seed["track_name"])
        seed_artists = normalize_keyword(seed["artists"])
        same_title = (
            result["track_name"].fillna("").str.casefold().eq(seed_title)
            & result["artists"].fillna("").str.casefold().eq(seed_artists)
        )
        result = result.loc[~same_title].copy()

    filter_mask = build_score_filter_mask(
        result,
        allowed_genres=allowed_genres,
        exclude_explicit=exclude_explicit,
        min_popularity=min_popularity,
    )
    result["_filter_pass"] = filter_mask

    # 音频距离先筛出较大的近邻集，再用流派 / 喜爱相似度软重排。
    # 启用筛选时，优先在通过筛选的歌里取近邻，避免短名单被 0 分歌占满。
    candidate_count = min(len(result), max(top_n * 50, 1))
    if filters_enabled:
        passing = result.loc[result["_filter_pass"]]
        result = passing.nsmallest(
            min(candidate_count, len(passing)), "_distance"
        ).copy()
    else:
        result = result.nsmallest(candidate_count, "_distance").copy()

    seed_genres = seed["track_genre"] if "track_genre" in seed.index else ()
    result["_genre_similarity"] = result["track_genre"].map(
        lambda genres: _genre_similarity(seed_genres, genres)
    )
    result["_audio_similarity"] = 1 / (1 + result["_distance"])

    if favorite_rows is None:
        result["_favorite_similarity"] = 0.0
    else:
        fav_matrix = favorite_rows[features].to_numpy(dtype=float)
        if not np.isfinite(fav_matrix).all():
            raise ValueError("喜爱歌曲的推荐特征包含无效数值")
        fav_z = (fav_matrix - mean) / std
        candidate_z = standardized[result["_pool_index"].to_numpy()]

        # 候选 × 喜爱：音频相似度
        # diff[c, f, d] = candidate_z[c, d] - fav_z[f, d]
        diff = candidate_z[:, None, :] - fav_z[None, :, :]
        fav_distances = np.sqrt((diff ** 2).mean(axis=2))
        fav_audio = 1 / (1 + fav_distances)

        fav_genres = [
            row["track_genre"] if "track_genre" in favorite_rows.columns else ()
            for _, row in favorite_rows.iterrows()
        ]
        fav_genre = np.asarray(
            [
                [
                    _genre_similarity(candidate_genres, liked_genres)
                    for liked_genres in fav_genres
                ]
                for candidate_genres in result["track_genre"]
            ],
            dtype=float,
        )
        # 与改进文档一致：对每首喜爱歌先融合音频与流派，再取均值。
        result["_favorite_similarity"] = (
            (fav_audio + fav_genre) / 2
        ).mean(axis=1)

    audio_weight = 1 - genre_weight - favorite_weight
    raw_score = (
        audio_weight * result["_audio_similarity"]
        + genre_weight * result["_genre_similarity"]
        + favorite_weight * result["_favorite_similarity"]
    )
    # 不符合筛选条件的歌匹配度直接定为 0。
    result["_combined_similarity"] = raw_score * result["_filter_pass"].astype(float)
    result = (
        result.loc[result["_combined_similarity"] > 0]
        .sort_values(
            ["_combined_similarity", "popularity", "_distance", "track_id"],
            ascending=[False, False, True, True],
        )
        .head(top_n)
        .copy()
    )

    result["匹配度"] = (result["_combined_similarity"] * 100).round(1)
    result["音频相似度"] = (result["_audio_similarity"] * 100).round(1)
    result["流派相似度"] = (result["_genre_similarity"] * 100).round(1)
    drop_columns = [
        "_distance",
        "_pool_index",
        "_filter_pass",
        "_audio_similarity",
        "_genre_similarity",
        "_favorite_similarity",
        "_combined_similarity",
    ]
    if "explicit" in result.columns and "explicit" not in SEARCH_COLUMNS:
        drop_columns.append("explicit")
    if favorite_weight > 0:
        result["喜爱相似度"] = (result["_favorite_similarity"] * 100).round(1)
    return result.drop(columns=drop_columns).reset_index(drop=True)


def main():
    dataset_path = Path(__file__).resolve().with_name("dataset.csv")
    data = dp.preprocess_data(dataset_path)

    while True:
        try:
            query = input(
                "\n请输入歌名、歌手名或 track_id（直接回车退出）："
            ).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not query:
            break

        results = search(data, query)
        print_results(results)
        if results.empty:
            continue

        choice = input(
            "这几首歌是你想要的吗？输入序号获取相似歌曲推荐（直接回车跳过）："
        ).strip()
        if not choice:
            continue
        if not choice.isdigit() or not 1 <= int(choice) <= len(results):
            print(f"请输入 1 到 {len(results)} 之间的有效序号。")
            continue

        seed = data.loc[
            data["track_id"] == results.iloc[int(choice) - 1]["track_id"]
        ].iloc[0]
        recommendations = recommend_similar_songs(data, seed)
        print(
            f"\n与《{seed['track_name']}》风格相似的 "
            f"{len(recommendations)} 首歌曲："
        )
        print_results(recommendations)


if __name__ == "__main__":
    main()
