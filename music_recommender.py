"""基于音频特征、流派与收藏画像的相似歌曲推荐。"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import data_preprocessor as dp
import search_service as ss
from recommender_utils import (
    RECOMMENDATION_FACTORS,
    SEARCH_COLUMNS,
    add_song_identity_columns,
    build_score_filter_mask,
    coerce_favorites,
    coerce_genres,
    coerce_seed,
    normalize_features,
    normalize_genre_filter,
    normalize_keyword,
    print_results,
    select_most_popular_song_versions,
    validate_min_popularity,
    validate_optional_positive_integer,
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


@dataclass(slots=True)
class RecommendationIndex:
    """可复用的曲库标准化结果，避免每次推荐重复预处理全量特征。"""

    tracks: pd.DataFrame
    features: tuple[str, ...]
    pool: pd.DataFrame
    mean: np.ndarray
    std: np.ndarray
    standardized: np.ndarray
    genre_sets: tuple[frozenset[str], ...]


def _jaccard_similarity(left: frozenset[str], right: frozenset[str]) -> float:
    """计算两个已经规范化的集合的 Jaccard 相似度。"""
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def _genre_similarity(seed_genres, candidate_genres):
    """兼容旧测试与调用：计算两个流派值的 Jaccard 相似度。"""
    return _jaccard_similarity(
        coerce_genres(seed_genres),
        coerce_genres(candidate_genres),
    )


def build_recommendation_index(
    df: pd.DataFrame,
    features: Iterable[str] | None = None,
) -> RecommendationIndex:
    """预计算全曲库特征，供多次搜索、筛选和收藏变化时复用。"""
    features = tuple(normalize_features(features, RECOMMENDATION_FACTORS))
    validate_unique_tracks(df, set(SEARCH_COLUMNS) | set(features))

    pool = select_most_popular_song_versions(df).dropna(
        subset=list(features)
    ).reset_index(drop=True)
    if pool.empty:
        raise ValueError("有效推荐池为空，无法计算相似度")

    try:
        feature_matrix = pool.loc[:, features].to_numpy(dtype=float)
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
    if not np.isfinite(standardized).all():
        raise ValueError("推荐特征标准化产生了无效数值")

    return RecommendationIndex(
        tracks=df,
        features=features,
        pool=pool,
        mean=mean,
        std=std,
        standardized=standardized,
        genre_sets=tuple(pool["track_genre"].map(coerce_genres)),
    )


def _resolve_recommendation_index(
    catalog: pd.DataFrame | RecommendationIndex,
    features,
) -> RecommendationIndex:
    if not isinstance(catalog, RecommendationIndex):
        return build_recommendation_index(catalog, features)

    if features is not None:
        requested = tuple(normalize_features(features, RECOMMENDATION_FACTORS))
        if requested != catalog.features:
            raise ValueError(
                "features 必须与 RecommendationIndex 构建时的特征一致"
            )
    return catalog


def _empty_recommendation_result(
    source: pd.DataFrame,
    *,
    include_favorite_similarity: bool,
) -> pd.DataFrame:
    result = source.loc[:, SEARCH_COLUMNS].iloc[0:0].copy()
    result["匹配度"] = pd.Series(dtype=float)
    result["音频相似度"] = pd.Series(dtype=float)
    result["流派相似度"] = pd.Series(dtype=float)
    if include_favorite_similarity:
        result["喜爱相似度"] = pd.Series(dtype=float)
    return result.reset_index(drop=True)


def _normalize_active_weights(
    genre_weight: float,
    favorite_weight: float,
    *,
    has_seed_genres: bool,
    has_favorites: bool,
) -> tuple[float, float, float]:
    """移除不可用信号后，将仍然有效的权重重新归一化。"""
    audio_weight = 1.0 - genre_weight - favorite_weight
    active = np.asarray(
        [
            audio_weight,
            genre_weight if has_seed_genres else 0.0,
            favorite_weight if has_favorites else 0.0,
        ],
        dtype=float,
    )
    total = float(active.sum())
    if np.isclose(total, 0):
        return 1.0, 0.0, 0.0
    active /= total
    return tuple(float(weight) for weight in active)


def _apply_diversity_limits(
    ranked: pd.DataFrame,
    top_n: int,
    *,
    max_tracks_per_artist: int | None,
    max_tracks_per_album: int | None,
) -> pd.DataFrame:
    if max_tracks_per_artist is None and max_tracks_per_album is None:
        return ranked.head(top_n).copy()

    artist_counts: dict[str, int] = {}
    album_counts: dict[tuple[str, str], int] = {}
    selected_indices = []
    for index, row in ranked.iterrows():
        artist = normalize_keyword(row["artists"])
        album = (artist, normalize_keyword(row["album_name"]))
        if (
            max_tracks_per_artist is not None
            and artist_counts.get(artist, 0) >= max_tracks_per_artist
        ):
            continue
        if (
            max_tracks_per_album is not None
            and album_counts.get(album, 0) >= max_tracks_per_album
        ):
            continue

        selected_indices.append(index)
        artist_counts[artist] = artist_counts.get(artist, 0) + 1
        album_counts[album] = album_counts.get(album, 0) + 1
        if len(selected_indices) == top_n:
            break
    return ranked.loc[selected_indices].copy()


def recommend_similar_songs(
    df: pd.DataFrame | RecommendationIndex,
    seed: str | pd.Series | pd.DataFrame,
    top_n: int = 30,
    features: Iterable[str] | None = None,
    exclude_same_release: bool = True,
    genre_weight: float = 0.15,
    favorites: pd.DataFrame | pd.Series | None = None,
    favorite_weight: float = 0.3,
    genres: str | tuple[str, ...] | list[str] | set[str] | None = None,
    exclude_explicit: bool = False,
    min_popularity: float | None = None,
    favorite_top_k: int = 3,
    chunk_size: int = 4096,
    max_tracks_per_artist: int | None = None,
    max_tracks_per_album: int | None = None,
    exclude_same_title: bool | None = None,
) -> pd.DataFrame:
    """根据音频特征、流派与可选的用户喜爱画像推荐相似歌曲（Top-N）。

    seed 可以是 track_id、Series 或单行 DataFrame。
    favorites 为用户喜爱歌曲表（可多行）；favorite_weight 为 0 或无收藏时不启用。
    收藏画像默认取候选与最相似的 3 首收藏的平均相似度。

    df 可以是原始歌曲 DataFrame，也可以是 build_recommendation_index() 生成的
    RecommendationIndex。重复推荐时使用后者可以复用全曲库标准化结果。

    推荐池会将同歌名、同歌手的跨专辑记录归并为流行度最高的版本；
    exclude_same_release=True 时还会排除种子歌曲的所有跨专辑版本。

    筛选参数（genres / exclude_explicit / min_popularity）：
    不满足条件的候选歌会在评分前排除，不再进入最终 Top-N。

    最终匹配度：

        GRADE = I(filter) * ((1 - g - f) * S_audio + g * S_genre + f * S_favorite)

    其中 S_favorite 为候选歌与最相似的 favorite_top_k 首收藏的平均相似度；
    单首收藏有流派时融合音频与流派 Jaccard，没有流派时只使用音频相似度。
    某类信号不可用时，程序会将其权重从公式中移除并归一化剩余权重。
    """
    top_n = validate_positive_integer(top_n, "top_n")
    favorite_top_k = validate_positive_integer(favorite_top_k, "favorite_top_k")
    chunk_size = validate_positive_integer(chunk_size, "chunk_size")
    max_tracks_per_artist = validate_optional_positive_integer(
        max_tracks_per_artist, "max_tracks_per_artist"
    )
    max_tracks_per_album = validate_optional_positive_integer(
        max_tracks_per_album, "max_tracks_per_album"
    )
    genre_weight = validate_unit_weight(genre_weight, "genre_weight")
    favorite_weight = validate_unit_weight(favorite_weight, "favorite_weight")
    if genre_weight + favorite_weight > 1:
        raise ValueError("genre_weight + favorite_weight 不能大于 1")
    if exclude_same_title is not None:
        if not isinstance(exclude_same_title, bool):
            raise TypeError("exclude_same_title 必须是布尔值")
        exclude_same_release = exclude_same_title
    if not isinstance(exclude_same_release, bool):
        raise TypeError("exclude_same_release 必须是布尔值")
    if not isinstance(exclude_explicit, bool):
        raise TypeError("exclude_explicit 必须是布尔值")

    allowed_genres = normalize_genre_filter(genres)
    min_popularity = validate_min_popularity(min_popularity)
    recommendation_index = _resolve_recommendation_index(df, features)
    tracks = recommendation_index.tracks
    features = list(recommendation_index.features)
    if exclude_explicit and "explicit" not in tracks.columns:
        raise ValueError("排除显式内容时数据中需要 explicit 字段")

    seed = coerce_seed(seed, tracks)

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

    seed_z = (
        seed_vector - recommendation_index.mean
    ) / recommendation_index.std

    favorite_rows = None
    fav_matrix = None
    if favorite_weight > 0:
        favorite_rows = coerce_favorites(favorites, features)
    if favorite_rows is not None:
        try:
            fav_matrix = favorite_rows[features].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("喜爱歌曲的推荐特征必须是数值") from exc
        if not np.isfinite(fav_matrix).all():
            raise ValueError("喜爱歌曲的推荐特征包含无效数值")

    result_columns = list(SEARCH_COLUMNS)
    if exclude_explicit:
        result_columns = list(dict.fromkeys([*SEARCH_COLUMNS, "explicit"]))
    result = recommendation_index.pool.loc[:, result_columns].copy()
    result["_pool_index"] = np.arange(len(recommendation_index.pool))

    seed_track_id = ""
    if "track_id" in seed.index and pd.notna(seed["track_id"]):
        seed_track_id = str(seed["track_id"]).strip()
    if seed_track_id:
        result = result.loc[result["track_id"] != seed_track_id].copy()

    if favorite_rows is not None and seed_track_id and "track_id" in favorite_rows:
        favorite_rows = favorite_rows.loc[
            favorite_rows["track_id"].astype(str).str.strip() != seed_track_id
        ].reset_index(drop=True)
        if favorite_rows.empty:
            favorite_rows = None
            fav_matrix = None
        else:
            fav_matrix = favorite_rows[features].to_numpy(dtype=float)

    if favorite_rows is not None and "track_id" in favorite_rows.columns:
        liked_ids = {
            str(track_id).strip()
            for track_id in favorite_rows["track_id"]
            if pd.notna(track_id) and str(track_id).strip()
        }
        if liked_ids:
            result = result.loc[~result["track_id"].isin(liked_ids)].copy()

    if (
        favorite_rows is not None
        and {"track_name", "artists"} <= set(favorite_rows.columns)
    ):
        favorite_keyed = add_song_identity_columns(favorite_rows)
        favorite_song_keys = set(
            zip(
                favorite_keyed["_song_title_key"],
                favorite_keyed["_song_artist_key"],
                strict=False,
            )
        )
        result_keyed = add_song_identity_columns(result)
        liked_song_mask = pd.Series(
            list(
                zip(
                    result_keyed["_song_title_key"],
                    result_keyed["_song_artist_key"],
                    strict=False,
                )
            ),
            index=result.index,
        ).isin(favorite_song_keys)
        result = result.loc[~liked_song_mask].copy()

    if (
        exclude_same_release
        and "track_name" in seed.index
        and "artists" in seed.index
    ):
        seed_title = normalize_keyword(seed["track_name"])
        seed_artists = normalize_keyword(seed["artists"])
        same_song = (
            result["track_name"].fillna("").str.casefold().eq(seed_title)
            & result["artists"].fillna("").str.casefold().eq(seed_artists)
        )
        # 推荐池已经只保留同歌名、同歌手的最高流行度版本；若种子是其他
        # 发行版本，仍要排除其对应的最高流行度版本，避免把同一首歌推荐回来。
        result = result.loc[~same_song].copy()

    filter_mask = build_score_filter_mask(
        result,
        allowed_genres=allowed_genres,
        exclude_explicit=exclude_explicit,
        min_popularity=min_popularity,
    )
    result = result.loc[filter_mask].copy()

    seed_genre_set = coerce_genres(
        seed["track_genre"] if "track_genre" in seed.index else ()
    )
    audio_weight, active_genre_weight, active_favorite_weight = (
        _normalize_active_weights(
            genre_weight,
            favorite_weight,
            has_seed_genres=bool(seed_genre_set),
            has_favorites=favorite_rows is not None,
        )
    )
    include_favorite_similarity = active_favorite_weight > 0
    if result.empty:
        return _empty_recommendation_result(
            recommendation_index.pool,
            include_favorite_similarity=include_favorite_similarity,
        )

    pool_positions = result["_pool_index"].to_numpy(dtype=int)
    distances = np.empty(len(result), dtype=float)
    audio_similarities = np.empty(len(result), dtype=float)
    genre_similarities = np.zeros(len(result), dtype=float)
    favorite_similarities = np.zeros(len(result), dtype=float)

    fav_z = None
    favorite_genre_sets: tuple[frozenset[str], ...] = ()
    if favorite_rows is not None and fav_matrix is not None:
        fav_z = (
            fav_matrix - recommendation_index.mean
        ) / recommendation_index.std
        if "track_genre" in favorite_rows.columns:
            favorite_genre_sets = tuple(
                favorite_rows["track_genre"].map(coerce_genres)
            )
        else:
            favorite_genre_sets = tuple(
                frozenset() for _ in range(len(favorite_rows))
            )

    # 精确计算全部有效候选；分块只限制峰值内存，不改变全局 Top-N。
    for start in range(0, len(result), chunk_size):
        stop = min(start + chunk_size, len(result))
        chunk_positions = pool_positions[start:stop]
        candidate_z = recommendation_index.standardized[chunk_positions]
        difference = candidate_z - seed_z
        chunk_distances = np.sqrt((difference ** 2).mean(axis=1))
        distances[start:stop] = chunk_distances
        audio_similarities[start:stop] = 1 / (1 + chunk_distances)

        candidate_genre_sets = [
            recommendation_index.genre_sets[position]
            for position in chunk_positions
        ]
        if seed_genre_set:
            genre_similarities[start:stop] = np.fromiter(
                (
                    _jaccard_similarity(seed_genre_set, candidate_genres)
                    for candidate_genres in candidate_genre_sets
                ),
                dtype=float,
                count=stop - start,
            )

        if fav_z is not None:
            # 候选 × 收藏 × 特征；分块避免大型歌单造成内存峰值。
            favorite_difference = candidate_z[:, None, :] - fav_z[None, :, :]
            favorite_distances = np.sqrt(
                (favorite_difference ** 2).mean(axis=2)
            )
            blended = 1 / (1 + favorite_distances)
            for favorite_index, favorite_genres in enumerate(
                favorite_genre_sets
            ):
                if not favorite_genres:
                    continue
                favorite_genre_similarity = np.fromiter(
                    (
                        _jaccard_similarity(candidate_genres, favorite_genres)
                        for candidate_genres in candidate_genre_sets
                    ),
                    dtype=float,
                    count=stop - start,
                )
                blended[:, favorite_index] = (
                    blended[:, favorite_index] + favorite_genre_similarity
                ) / 2

            top_k = min(favorite_top_k, blended.shape[1])
            nearest = np.partition(
                blended,
                blended.shape[1] - top_k,
                axis=1,
            )[:, -top_k:]
            favorite_similarities[start:stop] = nearest.mean(axis=1)

    if not np.isfinite(distances).all():
        raise ValueError("距离计算产生了无效数值，请检查特征")

    result["_distance"] = distances
    result["_audio_similarity"] = audio_similarities
    result["_genre_similarity"] = genre_similarities
    result["_favorite_similarity"] = favorite_similarities
    result["_combined_similarity"] = (
        audio_weight * audio_similarities
        + active_genre_weight * genre_similarities
        + active_favorite_weight * favorite_similarities
    )
    ranked = result.loc[result["_combined_similarity"] > 0].sort_values(
        ["_combined_similarity", "popularity", "_distance", "track_id"],
        ascending=[False, False, True, True],
    )
    result = _apply_diversity_limits(
        ranked,
        top_n,
        max_tracks_per_artist=max_tracks_per_artist,
        max_tracks_per_album=max_tracks_per_album,
    )

    result["匹配度"] = (result["_combined_similarity"] * 100).round(1)
    result["音频相似度"] = (result["_audio_similarity"] * 100).round(1)
    result["流派相似度"] = (result["_genre_similarity"] * 100).round(1)
    drop_columns = [
        "_distance",
        "_pool_index",
        "_audio_similarity",
        "_genre_similarity",
        "_favorite_similarity",
        "_combined_similarity",
    ]
    if "explicit" in result.columns and "explicit" not in SEARCH_COLUMNS:
        drop_columns.append("explicit")
    if include_favorite_similarity:
        result["喜爱相似度"] = (result["_favorite_similarity"] * 100).round(1)
    return result.drop(columns=drop_columns).reset_index(drop=True)


def main():
    dataset_path = Path(__file__).resolve().with_name("dataset.csv")
    data = dp.preprocess_data(dataset_path)
    recommendation_index = build_recommendation_index(data)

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
        recommendations = recommend_similar_songs(recommendation_index, seed)
        print(
            f"\n与《{seed['track_name']}》风格相似的 "
            f"{len(recommendations)} 首歌曲："
        )
        print_results(recommendations)


if __name__ == "__main__":
    main()
