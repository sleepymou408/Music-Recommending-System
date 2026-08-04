import math
from collections.abc import Mapping
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import pandas as pd

import data_preprocessor as dp
import preset as ps


# 默认只使用音频特征计算风格相似度，流行度仅用于次级排序。
RECOMMENDATION_FACTORS = tuple(ps.AUDIO_FEATURES)

# 搜索和推荐结果需要展示的字段。
SEARCH_COLUMNS = (
    "track_id",
    "track_name",
    "artists",
    "album_name",
    "track_genre",
    "popularity",
)

# 统一搜索结果中不同匹配方式的排序优先级。
MATCH_PRIORITY = {
    "歌名-精确": 0,
    "歌名-开头": 1,
    "歌手": 2,
    "歌名-包含": 3,
}


def _validate_positive_integer(value, name):
    """校验正整数参数，并统一转换为 Python int。"""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} 必须是整数")

    value = int(value)
    if value < 1:
        raise ValueError(f"{name} 必须大于等于 1")
    return value


def _validate_unique_tracks(df, required_columns=()):
    """验证输入是预处理完成后的一行一首歌曲数据。"""
    required = {"track_id", *required_columns}
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"数据中缺少字段：{sorted(missing_columns)}，"
            "请先使用 data_preprocessor.preprocess_data() 处理数据"
        )

    if df["track_id"].isna().any():
        raise ValueError("数据中存在缺失的 track_id")

    duplicate_mask = df["track_id"].duplicated(keep=False)
    if duplicate_mask.any():
        duplicate_ids = int(df.loc[duplicate_mask, "track_id"].nunique())
        raise ValueError(
            f"数据中仍有 {duplicate_ids} 个重复 track_id，"
            "请检查预处理流程"
        )


def prepare_search_base(df):
    """提取唯一歌曲表中的搜索展示字段。"""
    _validate_unique_tracks(df, SEARCH_COLUMNS)
    return df.loc[:, SEARCH_COLUMNS].copy()


def _normalize_keyword(query):
    """清理用户输入，忽略大小写和首尾空格。"""
    if query is None:
        return ""
    return str(query).strip().casefold()


def _empty_search_result(base):
    result = base.iloc[0:0].copy()
    result["匹配方式"] = pd.Series(dtype="string")
    return result


def _search_track_name_in_base(base, keyword):
    if not keyword:
        return _empty_search_result(base)

    names = base["track_name"].fillna("").str.casefold()
    contains = names.str.contains(keyword, na=False, regex=False)

    result = base.loc[contains].copy()
    matched_names = names.loc[contains]
    result["匹配方式"] = np.select(
        [
            matched_names == keyword,
            matched_names.str.startswith(keyword),
        ],
        ["歌名-精确", "歌名-开头"],
        default="歌名-包含",
    )
    result["_priority"] = result["匹配方式"].map(MATCH_PRIORITY)
    return (
        result.sort_values(
            ["_priority", "popularity", "track_id"],
            ascending=[True, False, True],
        )
        .drop(columns="_priority")
        .reset_index(drop=True)
    )


def _search_artist_in_base(base, keyword):
    if not keyword:
        return _empty_search_result(base)

    artists = base["artists"].fillna("").str.casefold()
    mask = artists.str.contains(keyword, na=False, regex=False)

    result = base.loc[mask].copy()
    result["匹配方式"] = "歌手"
    return result.sort_values(
        ["popularity", "track_id"],
        ascending=[False, True],
    ).reset_index(drop=True)


def search_by_id(df, query):
    """按 track_id 精确搜索歌曲。"""
    base = prepare_search_base(df)
    track_id = "" if query is None else str(query).strip()

    result = base.loc[base["track_id"] == track_id].copy()
    result["匹配方式"] = "ID"
    return result.reset_index(drop=True)


def search_by_track_name(df, query):
    """按歌名模糊搜索，并按匹配类型和流行度排序。"""
    base = prepare_search_base(df)
    return _search_track_name_in_base(base, _normalize_keyword(query))


def search_by_artist(df, query):
    """按歌手名模糊搜索，并按流行度排序。"""
    base = prepare_search_base(df)
    return _search_artist_in_base(base, _normalize_keyword(query))


def search(df, query, top_n=10):
    """统一搜索入口：输入歌名、track_id 或歌手名。"""
    top_n = _validate_positive_integer(top_n, "top_n")
    base = prepare_search_base(df)

    track_id = "" if query is None else str(query).strip()
    id_hits = base.loc[base["track_id"] == track_id].copy()
    if not id_hits.empty:
        id_hits["匹配方式"] = "ID"
        return id_hits.head(top_n).reset_index(drop=True)

    keyword = _normalize_keyword(query)
    if not keyword:
        return _empty_search_result(base)

    combined = pd.concat(
        [
            _search_track_name_in_base(base, keyword),
            _search_artist_in_base(base, keyword),
        ],
        ignore_index=True,
    )
    if combined.empty:
        return combined

    combined["_priority"] = combined["匹配方式"].map(MATCH_PRIORITY)
    return (
        combined.sort_values(
            ["_priority", "popularity", "track_id"],
            ascending=[True, False, True],
        )
        # 同一歌曲可能同时匹配歌名和歌手，保留优先级更高的匹配。
        .drop_duplicates(subset="track_id", keep="first")
        .drop(columns="_priority")
        .head(top_n)
        .reset_index(drop=True)
    )


def _normalize_features(features):
    if features is None:
        return list(RECOMMENDATION_FACTORS)
    if isinstance(features, str):
        raise TypeError("features 必须是特征名称序列，不能是单个字符串")

    try:
        normalized = [str(feature).strip() for feature in features]
    except TypeError as exc:
        raise TypeError("features 必须是特征名称序列") from exc

    if not normalized or any(not feature for feature in normalized):
        raise ValueError("至少需要一个有效的推荐特征")
    if len(normalized) != len(set(normalized)):
        raise ValueError("推荐特征不能重复")
    return normalized


def _normalize_weights(features, weights):
    if weights is None:
        weights = {}
    if not isinstance(weights, Mapping):
        raise TypeError("weights 必须是特征权重字典")

    unknown_features = set(weights) - set(features)
    if unknown_features:
        raise ValueError(
            f"权重中包含未知特征：{sorted(unknown_features)}"
        )

    normalized = {}
    for feature in features:
        value = weights.get(feature, 1.0)
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{feature} 的权重必须是数值")

        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{feature} 的权重必须是有限数值")
        if value < 0:
            raise ValueError(f"{feature} 的权重不能为负数")
        normalized[feature] = value

    if not any(value > 0 for value in normalized.values()):
        raise ValueError("至少需要一个权重大于 0 的特征")
    return normalized


def _validate_genre_weight(genre_weight):
    if isinstance(genre_weight, bool) or not isinstance(genre_weight, Real):
        raise TypeError("genre_weight 必须是数值")

    genre_weight = float(genre_weight)
    if not math.isfinite(genre_weight) or not 0 <= genre_weight <= 1:
        raise ValueError("genre_weight 必须是 0 到 1 之间的有限数值")
    return genre_weight


def _coerce_genres(value):
    """将流派元组或旧版单流派字符串转换为规范化集合。"""
    if isinstance(value, str):
        values = (value,)
    elif isinstance(value, (tuple, list, set, frozenset)):
        values = value
    elif value is None or value is pd.NA:
        values = ()
    else:
        values = (value,)

    return frozenset(
        str(genre).strip().casefold()
        for genre in values
        if str(genre).strip()
    )


def _genre_similarity(seed_genres, candidate_genres):
    """计算两个流派集合的 Jaccard 相似度。"""
    seed_set = _coerce_genres(seed_genres)
    candidate_set = _coerce_genres(candidate_genres)
    union = seed_set | candidate_set
    if not union:
        return 0.0
    return len(seed_set & candidate_set) / len(union)


def _normalize_main_artist(artists):
    return (
        str(artists)
        .split(";", maxsplit=1)[0]
        .strip()
        .casefold()
    )


def recommend_similar_songs(
    df,
    seed_track_id,
    top_n=30,
    max_per_artist=2,
    features=None,
    weights=None,
    exclude_same_title=True,
    genre_weight=0.15,
):
    """根据音频特征和流派信息推荐相似歌曲（Top-N）。

    音频部分使用标准化后的加权欧氏距离：

        d(x, t) = sqrt(Σ wᵢ(zᵢ(x) - zᵢ(t))² / Σ wᵢ)

    音频相似度为 1 / (1 + d)，流派相似度使用 Jaccard 系数。
    最终匹配度由音频相似度和流派相似度按 genre_weight 加权。
    popularity 不参与风格距离，只作为综合匹配度相同时的次级排序。
    """
    top_n = _validate_positive_integer(top_n, "top_n")
    max_per_artist = _validate_positive_integer(
        max_per_artist, "max_per_artist"
    )
    genre_weight = _validate_genre_weight(genre_weight)
    if not isinstance(exclude_same_title, bool):
        raise TypeError("exclude_same_title 必须是布尔值")

    features = _normalize_features(features)
    weights = _normalize_weights(features, weights)
    required_columns = set(SEARCH_COLUMNS) | set(features)
    _validate_unique_tracks(df, required_columns)

    seed_track_id = "" if seed_track_id is None else str(seed_track_id).strip()
    if not seed_track_id:
        raise ValueError("seed_track_id 不能为空")

    seed_rows = df.loc[df["track_id"] == seed_track_id]
    if seed_rows.empty:
        raise ValueError(f"没有找到 track_id 为 {seed_track_id} 的歌曲")
    seed = seed_rows.iloc[0]

    missing_seed_features = [
        feature for feature in features if pd.isna(seed[feature])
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

    is_seed = (pool["track_id"] == seed_track_id).to_numpy()
    if is_seed.sum() != 1:
        raise ValueError("种子歌曲在有效推荐池中不存在或不唯一")

    mean = feature_matrix.mean(axis=0)
    std = feature_matrix.std(axis=0)
    std[np.isclose(std, 0)] = 1.0
    standardized = (feature_matrix - mean) / std

    weight_vector = np.asarray(
        [weights[feature] for feature in features], dtype=float
    )
    differences = standardized - standardized[is_seed][0]
    distances = np.sqrt(
        (differences ** 2 * weight_vector).sum(axis=1)
        / weight_vector.sum()
    )
    if not np.isfinite(distances).all():
        raise ValueError("距离计算产生了无效数值，请检查特征和权重")

    result = pool.loc[:, SEARCH_COLUMNS].copy()
    result["_distance"] = distances
    result = result.loc[~is_seed].copy()

    if exclude_same_title:
        seed_title = _normalize_keyword(seed["track_name"])
        seed_artists = _normalize_keyword(seed["artists"])
        same_title = (
            result["track_name"].fillna("").str.casefold().eq(seed_title)
            & result["artists"].fillna("").str.casefold().eq(seed_artists)
        )
        result = result.loc[~same_title].copy()

    # 音频距离先筛出较大的近邻集，再用流派相似度软重排。
    candidate_count = min(len(result), max(top_n * 50, 1000))
    result = result.nsmallest(candidate_count, "_distance").copy()

    seed_genres = seed["track_genre"]
    result["_genre_similarity"] = result["track_genre"].map(
        lambda genres: _genre_similarity(seed_genres, genres)
    )
    result["_audio_similarity"] = 1 / (1 + result["_distance"])
    result["_combined_similarity"] = (
        (1 - genre_weight) * result["_audio_similarity"]
        + genre_weight * result["_genre_similarity"]
    )
    result = result.sort_values(
        ["_combined_similarity", "popularity", "_distance", "track_id"],
        ascending=[False, False, True, True],
    )

    artist_counts = {}
    kept_indices = []
    for row in result.itertuples():
        main_artist = _normalize_main_artist(row.artists)
        current_count = artist_counts.get(main_artist, 0)
        if current_count >= max_per_artist:
            continue

        artist_counts[main_artist] = current_count + 1
        kept_indices.append(row.Index)
        if len(kept_indices) >= top_n:
            break

    result = result.loc[kept_indices].copy()
    result["匹配度"] = (result["_combined_similarity"] * 100).round(1)
    result["音频相似度"] = (result["_audio_similarity"] * 100).round(1)
    result["流派相似度"] = (result["_genre_similarity"] * 100).round(1)
    return (
        result.drop(
            columns=[
                "_distance",
                "_audio_similarity",
                "_genre_similarity",
                "_combined_similarity",
            ]
        )
        .reset_index(drop=True)
    )


def _format_genres(genres):
    if isinstance(genres, (tuple, list, set, frozenset)):
        return "、".join(str(genre) for genre in genres)
    if genres is None or genres is pd.NA:
        return ""
    return str(genres)


def print_search_results(results):
    """在控制台打印搜索或推荐结果。"""
    if results.empty:
        print("没有找到匹配的歌曲，请换个关键词试试。")
        return

    display = results.copy()
    if "track_genre" in display.columns:
        display["track_genre"] = display["track_genre"].map(_format_genres)

    display = display.rename(
        columns={
            "track_id": "ID",
            "track_name": "歌名",
            "artists": "歌手",
            "album_name": "专辑",
            "track_genre": "流派",
            "popularity": "流行度",
        }
    )
    display.insert(0, "序号", range(1, len(display) + 1))
    print(display.to_string(index=False))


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
        print_search_results(results)
        if results.empty:
            continue

        choice = input(
            "这十首歌你对哪首更感兴趣？输入序号获取相似歌曲推荐（直接回车跳过）："
        ).strip()
        if not choice:
            continue
        if not choice.isdigit() or not 1 <= int(choice) <= len(results):
            print(f"请输入 1 到 {len(results)} 之间的有效序号。")
            continue

        seed = results.iloc[int(choice) - 1]
        recommendations = recommend_similar_songs(data, seed["track_id"])
        print(
            f"\n与《{seed['track_name']}》风格相似的 "
            f"{len(recommendations)} 首歌曲："
        )
        print_search_results(recommendations)


if __name__ == "__main__":
    main()
