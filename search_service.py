"""歌曲搜索算法：按 track_id、歌名或歌手检索。"""

import numpy as np
import pandas as pd

from recommender_utils import (
    SEARCH_COLUMNS,
    normalize_keyword,
    select_canonical_track_for_id,
    select_most_popular_song_versions,
    validate_positive_integer,
    validate_unique_tracks,
)


# 统一搜索结果中不同匹配方式的排序优先级。
MATCH_PRIORITY = {
    "歌名-精确": 0,
    "歌名-开头": 1,
    "歌手": 2,
    "歌名-包含": 3,
}


def prepare_search_base(df):
    """提取搜索字段，并将跨专辑同歌归并为最高流行度版本。"""
    validate_unique_tracks(df, SEARCH_COLUMNS)
    return select_most_popular_song_versions(
        df.loc[:, SEARCH_COLUMNS].copy()
    )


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
    """按 track_id 搜索，并返回该歌曲的最高流行度发行版本。"""
    validate_unique_tracks(df, SEARCH_COLUMNS)
    track_id = "" if query is None else str(query).strip()
    result = select_canonical_track_for_id(df, track_id).loc[
        :, SEARCH_COLUMNS
    ]
    result["匹配方式"] = "ID"
    return result.reset_index(drop=True)


def search_by_track_name(df, query):
    """按歌名模糊搜索，并按匹配类型和流行度排序。"""
    base = prepare_search_base(df)
    return _search_track_name_in_base(base, normalize_keyword(query))


def search_by_artist(df, query):
    """按歌手名模糊搜索，并按流行度排序。"""
    base = prepare_search_base(df)
    return _search_artist_in_base(base, normalize_keyword(query))


def search(df, query, top_n=10):
    """统一搜索入口：输入歌名、track_id 或歌手名。"""
    top_n = validate_positive_integer(top_n, "top_n")
    track_id = "" if query is None else str(query).strip()
    id_hits = select_canonical_track_for_id(df, track_id).loc[
        :, SEARCH_COLUMNS
    ]
    if not id_hits.empty:
        id_hits["匹配方式"] = "ID"
        return id_hits.head(top_n).reset_index(drop=True)

    base = prepare_search_base(df)
    keyword = normalize_keyword(query)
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
