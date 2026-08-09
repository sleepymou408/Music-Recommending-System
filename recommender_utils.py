"""搜索与推荐共用的校验、规范化与打印工具。"""

import math
from numbers import Integral, Real

import numpy as np
import pandas as pd

# 搜索和推荐结果需要展示的字段。
SEARCH_COLUMNS = (
    "track_id",
    "track_name",
    "artists",
    "album_name",
    "track_genre",
    "popularity",
)

# 默认推荐用音频特征。
RECOMMENDATION_FACTORS = (
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "duration_min",
)


def validate_positive_integer(value, name):
    """校验正整数参数，并统一转换为 Python int。"""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} 必须是整数")

    value = int(value)
    if value < 1:
        raise ValueError(f"{name} 必须大于等于 1")
    return value


def validate_optional_positive_integer(value, name):
    """校验可选正整数；None 表示不启用对应限制。"""
    if value is None:
        return None
    return validate_positive_integer(value, name)


def validate_unit_weight(value, name):
    """校验 [0, 1] 区间内的有限数值权重。"""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} 必须是数值")

    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} 必须是 0 到 1 之间的有限数值")
    return value


def validate_unique_tracks(df, required_columns=()):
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


def normalize_keyword(query):
    """清理用户输入，忽略大小写和首尾空格。"""
    if query is None:
        return ""
    return str(query).strip().casefold()


def _normalized_text_series(values):
    """生成用于歌曲身份比较的规范文本，合并多余空白并忽略大小写。"""
    return (
        values.astype("string")
        .fillna("")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.casefold()
    )


def add_song_identity_columns(df):
    """添加内部歌名与歌手键，用于识别不同专辑中的同一首歌。"""
    missing = {"track_name", "artists"} - set(df.columns)
    if missing:
        raise ValueError(f"歌曲版本归并缺少字段：{sorted(missing)}")
    result = df.copy()
    result["_song_title_key"] = _normalized_text_series(result["track_name"])
    result["_song_artist_key"] = _normalized_text_series(result["artists"])
    return result


def select_most_popular_song_versions(df):
    """同歌名、同歌手的跨专辑版本只保留流行度最高的一首。

    流行度相同时按 track_id 升序稳定选择；结果恢复输入中的相对顺序。
    """
    validate_unique_tracks(
        df,
        {"track_name", "artists", "popularity"},
    )
    result = add_song_identity_columns(df)
    result["_source_order"] = np.arange(len(result))
    result["_popularity_sort"] = pd.to_numeric(
        result["popularity"], errors="coerce"
    )
    result = (
        result.sort_values(
            [
                "_song_title_key",
                "_song_artist_key",
                "_popularity_sort",
                "track_id",
            ],
            ascending=[True, True, False, True],
            na_position="last",
        )
        .drop_duplicates(
            subset=["_song_title_key", "_song_artist_key"],
            keep="first",
        )
        .sort_values("_source_order")
    )
    return result.drop(
        columns=[
            "_song_title_key",
            "_song_artist_key",
            "_source_order",
            "_popularity_sort",
        ]
    ).reset_index(drop=True)


def select_canonical_track_for_id(df, track_id):
    """将任意发行版本 ID 解析为同歌名同歌手的最高流行度版本。"""
    validate_unique_tracks(
        df,
        {"track_name", "artists", "popularity"},
    )
    normalized_id = "" if track_id is None else str(track_id).strip()
    matched = df.loc[df["track_id"].astype(str).eq(normalized_id)]
    if matched.empty:
        return df.iloc[0:0].copy()

    keyed = add_song_identity_columns(df)
    matched_index = matched.index[0]
    title_key = keyed.at[matched_index, "_song_title_key"]
    artist_key = keyed.at[matched_index, "_song_artist_key"]
    same_song = keyed.loc[
        keyed["_song_title_key"].eq(title_key)
        & keyed["_song_artist_key"].eq(artist_key)
    ].drop(columns=["_song_title_key", "_song_artist_key"])
    return select_most_popular_song_versions(same_song)


def normalize_features(features, default_features=None):
    """规范化推荐特征名称列表。"""
    if features is None:
        if default_features is None:
            default_features = RECOMMENDATION_FACTORS
        return list(default_features)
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


def coerce_genres(value):
    """将流派元组或旧版单流派字符串转换为规范化集合。"""
    if isinstance(value, str):
        values = (value,)
    elif isinstance(value, (tuple, list, set, frozenset)):
        values = value
    elif value is None or value is pd.NA:
        values = ()
    else:
        values = (value,)

    normalized = set()
    for genre in values:
        try:
            if bool(pd.isna(genre)):
                continue
        except (TypeError, ValueError):
            pass

        text = str(genre).strip().casefold()
        if text:
            normalized.add(text)
    return frozenset(normalized)


def coerce_seed(seed, tracks=None):
    """将种子歌统一为单行 Series。

    接受歌曲 ``track_id``、Series 或恰好一行的 DataFrame。使用 track_id 时
    必须同时传入已经聚合为一行一首歌曲的 tracks。
    """
    if isinstance(seed, pd.Series):
        seed_row = seed.copy()
    elif isinstance(seed, pd.DataFrame):
        if len(seed) != 1:
            raise ValueError("seed DataFrame 必须恰好包含 1 行")
        seed_row = seed.iloc[0].copy()
    elif isinstance(seed, str):
        track_id = seed.strip()
        if not track_id:
            raise ValueError("seed track_id 不能为空")
        if tracks is None:
            raise ValueError("使用 track_id 作为 seed 时必须提供 tracks")
        matches = tracks.loc[tracks["track_id"] == track_id]
        if matches.empty:
            raise ValueError(f"没有找到 track_id 为 {track_id} 的歌曲")
        if len(matches) != 1:
            raise ValueError(f"track_id 为 {track_id} 的歌曲不唯一")
        return matches.iloc[0].copy()
    else:
        raise TypeError(
            "seed 必须是 track_id、pandas Series 或单行 DataFrame"
        )

    # 搜索结果只含展示字段。若其中的 track_id 存在于曲库，先从曲库补全音频
    # 特征，再使用 seed 中的非缺失值覆盖，以兼容调用方构造的目标歌曲。
    if (
        tracks is not None
        and "track_id" in seed_row.index
        and pd.notna(seed_row["track_id"])
    ):
        track_id = str(seed_row["track_id"]).strip()
        matches = tracks.loc[tracks["track_id"] == track_id]
        if len(matches) > 1:
            raise ValueError(f"track_id 为 {track_id} 的歌曲不唯一")
        if len(matches) == 1:
            enriched = matches.iloc[0].copy()
            for column, value in seed_row.items():
                if pd.notna(value):
                    enriched[column] = value
            return enriched

    return seed_row


def coerce_favorites(favorites, features):
    """将用户喜爱歌曲统一为 DataFrame；无有效收藏时返回 None。"""
    if favorites is None:
        return None
    if isinstance(favorites, pd.Series):
        favorites = favorites.to_frame().T
    if not isinstance(favorites, pd.DataFrame):
        raise TypeError("favorites 必须是 pandas DataFrame 或 Series")
    if favorites.empty:
        return None

    missing = [
        feature
        for feature in features
        if feature not in favorites.columns
    ]
    if missing:
        raise ValueError(f"喜爱歌曲缺少推荐特征：{missing}")

    cleaned = favorites.dropna(subset=features).copy()
    if "track_id" in cleaned.columns:
        normalized_ids = cleaned["track_id"].astype("string").str.strip()
        identified = normalized_ids.notna() & normalized_ids.ne("")
        duplicate_ids = identified & normalized_ids.duplicated(keep="first")
        cleaned = cleaned.loc[~duplicate_ids]
    if cleaned.empty:
        return None
    return cleaned.reset_index(drop=True)


def normalize_genre_filter(genres):
    """规范化用户选择的流派筛选；None / 空表示不限制。"""
    if genres is None:
        return None
    if isinstance(genres, str):
        values = (genres,)
    elif isinstance(genres, (tuple, list, set, frozenset)):
        values = genres
    else:
        raise TypeError("genres 必须是字符串或流派名称序列")

    allowed = coerce_genres(values)
    return allowed or None


def validate_min_popularity(min_popularity):
    """校验最低流行度；None 表示不限制。"""
    if min_popularity is None:
        return None
    if isinstance(min_popularity, bool) or not isinstance(min_popularity, Real):
        raise TypeError("min_popularity 必须是数值")
    value = float(min_popularity)
    if not math.isfinite(value):
        raise ValueError("min_popularity 必须是有限数值")
    if not 0 <= value <= 100:
        raise ValueError("min_popularity 必须在 0 到 100 之间")
    return value


def build_score_filter_mask(
    frame,
    *,
    allowed_genres=None,
    exclude_explicit=False,
    min_popularity=None,
):
    """返回是否满足筛选条件的布尔 Series；不满足者后续匹配度置 0。"""
    if not isinstance(exclude_explicit, bool):
        raise TypeError("exclude_explicit 必须是布尔值")

    mask = pd.Series(True, index=frame.index)

    if allowed_genres is not None:
        if "track_genre" not in frame.columns:
            raise ValueError("按流派筛选时数据中需要 track_genre 字段")
        mask &= frame["track_genre"].map(
            lambda genres: bool(allowed_genres & coerce_genres(genres))
        )

    if min_popularity is not None:
        if "popularity" not in frame.columns:
            raise ValueError("按流行度筛选时数据中需要 popularity 字段")
        popularity = pd.to_numeric(frame["popularity"], errors="coerce")
        mask &= popularity.fillna(-1) >= min_popularity

    if exclude_explicit:
        if "explicit" not in frame.columns:
            raise ValueError("排除显式内容时数据中需要 explicit 字段")
        explicit = frame["explicit"]
        if explicit.dtype == object or str(explicit.dtype) == "string":
            true_values = {"true", "1", "yes"}
            is_explicit = explicit.fillna(False).map(
                lambda value: str(value).strip().casefold() in true_values
            )
        else:
            is_explicit = explicit.fillna(False).astype(bool)
        mask &= ~is_explicit

    return mask


def format_genres(genres):
    if isinstance(genres, (tuple, list, set, frozenset)):
        return "、".join(str(genre) for genre in genres)
    if genres is None or genres is pd.NA:
        return ""
    return str(genres)


def print_results(results):
    """在控制台打印搜索或推荐结果。"""
    if results.empty:
        print("没有找到匹配的歌曲，请换个关键词试试。")
        return

    display = results.copy()
    if "track_genre" in display.columns:
        display["track_genre"] = display["track_genre"].map(format_genres)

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
