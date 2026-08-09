"""流派与场景标签的统计画像、描述和代表歌曲服务。"""

from __future__ import annotations

from collections.abc import Iterable
from numbers import Integral, Real

import numpy as np
import pandas as pd


AUDIO_FEATURES = (
    "danceability",
    "energy",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
)

PROFILE_FEATURES = (
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "tempo",
)

PROFILE_LABELS = {
    "danceability": "舞蹈性",
    "energy": "能量",
    "valence": "愉悦度",
    "acousticness": "原声性",
    "tempo": "节奏",
}

TRACK_COLUMNS = (
    "track_id",
    "track_name",
    "artists",
    "album_name",
    "popularity",
)


def _require_columns(df: pd.DataFrame, columns: Iterable[str], context: str) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{context}需要 pandas DataFrame")
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"{context}缺少字段：{sorted(missing)}")


def _validate_positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} 必须是整数")
    value = int(value)
    if value < 1:
        raise ValueError(f"{name} 必须大于等于 1")
    return value


def expand_track_genres(df: pd.DataFrame) -> pd.DataFrame:
    """将歌曲的流派元组展开为一行一个“歌曲—流派”关系。"""
    _require_columns(df, {"track_id", "track_genre"}, "流派分析")
    data = (
        df.explode("track_genre", ignore_index=True)
        .dropna(subset=["track_genre"])
        .drop_duplicates(subset=["track_id", "track_genre"])
        .reset_index(drop=True)
    )
    data["track_genre"] = (
        data["track_genre"].astype("string").str.strip().replace("", pd.NA)
    )
    data = data.dropna(subset=["track_genre"]).reset_index(drop=True)
    data["track_genre"] = data["track_genre"].astype("category")
    return data


def list_genres(df: pd.DataFrame) -> list[str]:
    """返回曲库中全部标签，忽略大小写稳定排序。"""
    genres = expand_track_genres(df)["track_genre"].astype("string").unique()
    return sorted((str(genre) for genre in genres), key=str.casefold)


def _resolve_genre(expanded: pd.DataFrame, genre: str) -> str:
    if genre is None:
        raise ValueError("genre 不能为空")
    query = str(genre).strip().casefold()
    if not query:
        raise ValueError("genre 不能为空")
    available = {
        str(value).strip().casefold(): str(value)
        for value in expanded["track_genre"].astype("string").unique()
    }
    if query not in available:
        raise ValueError(f"没有找到标签：{genre}")
    return available[query]


def get_genre_tracks(df: pd.DataFrame, genre: str) -> tuple[str, pd.DataFrame]:
    """返回规范标签名及其一行一首的歌曲数据。"""
    expanded = expand_track_genres(df)
    resolved = _resolve_genre(expanded, genre)
    mask = expanded["track_genre"].astype("string").str.casefold().eq(
        resolved.casefold()
    )
    tracks = (
        expanded.loc[mask]
        .drop_duplicates(subset="track_id", keep="first")
        .reset_index(drop=True)
    )
    if tracks.empty:
        raise ValueError(f"标签 {resolved} 没有可用歌曲")
    return resolved, tracks


def analyze_genres_comprehensively(
    df: pd.DataFrame,
    trim_ratio: float = 0.1,
) -> pd.DataFrame:
    """计算各标签的流行度指数、排名和平均音频特征。"""
    if isinstance(trim_ratio, bool) or not isinstance(trim_ratio, Real):
        raise TypeError("trim_ratio 必须是数值")
    trim_ratio = float(trim_ratio)
    if not 0 <= trim_ratio < 0.5:
        raise ValueError("trim_ratio 必须大于等于 0 且小于 0.5")
    _require_columns(
        df,
        {"track_id", "track_genre", "popularity", *AUDIO_FEATURES},
        "流派综合分析",
    )
    data = expand_track_genres(df)
    genre_group = data.groupby("track_genre", observed=True)
    popularity_result = genre_group.agg(
        歌曲数量=("track_id", "nunique"),
        平均流行度=("popularity", "mean"),
        流行度中位数=("popularity", "median"),
        流行度标准差=("popularity", "std"),
    )

    def trimmed_mean(values: pd.Series) -> float:
        values = pd.to_numeric(values, errors="coerce").dropna().sort_values()
        trim_count = int(len(values) * trim_ratio)
        if trim_count == 0:
            return float(values.mean())
        return float(values.iloc[trim_count:-trim_count].mean())

    popularity_result["截尾平均流行度"] = genre_group["popularity"].apply(
        trimmed_mean
    )
    popularity_result["流行度指数"] = popularity_result["截尾平均流行度"]
    genre_features = genre_group[list(AUDIO_FEATURES)].mean().add_prefix(
        "平均_"
    )
    result = popularity_result.join(genre_features)
    result["流行度排名"] = (
        result["流行度指数"].rank(method="min", ascending=False).astype(int)
    )
    percentiles = result["流行度指数"].rank(method="average", pct=True)
    result["流行度等级"] = pd.cut(
        percentiles,
        bins=[0, 0.25, 0.5, 0.75, 1.0],
        labels=["较低", "一般", "较高", "热门"],
        include_lowest=True,
    )
    return result.sort_values("流行度指数", ascending=False).round(3)


def _profile_tables(expanded: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = (
        expanded.groupby("track_genre", observed=True)[list(PROFILE_FEATURES)]
        .mean()
        .dropna(how="all")
    )
    raw.index = raw.index.astype(str)
    minimum = raw.min(axis=0)
    span = (raw.max(axis=0) - minimum).replace(0, 1.0)
    normalized = (raw - minimum) / span
    return raw, normalized


def _select_popular_tracks(tracks: pd.DataFrame, top_n: int) -> pd.DataFrame:
    _require_columns(tracks, TRACK_COLUMNS, "热门歌曲选择")
    result = (
        tracks.drop_duplicates(subset="track_id", keep="first")
        .sort_values(
            ["popularity", "track_id"], ascending=[False, True], na_position="last"
        )
        .head(top_n)
        .loc[:, TRACK_COLUMNS]
        .reset_index(drop=True)
    )
    return result


def get_popular_tracks(
    df: pd.DataFrame,
    genre: str,
    top_n: int = 10,
) -> pd.DataFrame:
    """返回标签内流行度最高的唯一歌曲。"""
    top_n = _validate_positive_integer(top_n, "top_n")
    _, tracks = get_genre_tracks(df, genre)
    return _select_popular_tracks(tracks, top_n)


def _select_typical_tracks(
    df: pd.DataFrame,
    tracks: pd.DataFrame,
    top_n: int,
) -> pd.DataFrame:
    required = {"track_id", "popularity", *AUDIO_FEATURES}
    _require_columns(df, required, "典型歌曲选择")
    _require_columns(tracks, {*TRACK_COLUMNS, *AUDIO_FEATURES}, "典型歌曲选择")

    catalog = df.drop_duplicates(subset="track_id", keep="first").copy()
    catalog_matrix = catalog.loc[:, AUDIO_FEATURES].apply(
        pd.to_numeric, errors="coerce"
    )
    finite_catalog = np.isfinite(catalog_matrix.to_numpy(dtype=float)).all(axis=1)
    catalog_matrix = catalog_matrix.loc[finite_catalog]
    if catalog_matrix.empty:
        raise ValueError("曲库没有可用于典型歌曲计算的完整音频特征")

    genre_tracks = tracks.drop_duplicates(subset="track_id", keep="first").copy()
    genre_matrix = genre_tracks.loc[:, AUDIO_FEATURES].apply(
        pd.to_numeric, errors="coerce"
    )
    finite_genre = np.isfinite(genre_matrix.to_numpy(dtype=float)).all(axis=1)
    genre_tracks = genre_tracks.loc[finite_genre].reset_index(drop=True)
    genre_matrix = genre_matrix.loc[finite_genre].reset_index(drop=True)
    if genre_matrix.empty:
        raise ValueError("该标签没有具有完整音频特征的歌曲")

    mean = catalog_matrix.mean(axis=0).to_numpy(dtype=float)
    std = catalog_matrix.std(axis=0, ddof=0).to_numpy(dtype=float, copy=True)
    std[np.isclose(std, 0)] = 1.0
    candidate_z = (genre_matrix.to_numpy(dtype=float) - mean) / std
    center_z = candidate_z.mean(axis=0)
    distances = np.sqrt(((candidate_z - center_z) ** 2).mean(axis=1))

    result = genre_tracks.loc[:, TRACK_COLUMNS].copy()
    result["特征距离"] = distances
    result["典型度"] = (100 / (1 + distances)).round(1)
    return (
        result.sort_values(
            ["特征距离", "popularity", "track_id"],
            ascending=[True, False, True],
            na_position="last",
        )
        .head(top_n)
        .drop(columns="特征距离")
        .reset_index(drop=True)
    )


def get_typical_tracks(
    df: pd.DataFrame,
    genre: str,
    top_n: int = 10,
) -> pd.DataFrame:
    """返回标准化音频特征最接近标签中心的唯一歌曲。"""
    top_n = _validate_positive_integer(top_n, "top_n")
    _, tracks = get_genre_tracks(df, genre)
    return _select_typical_tracks(df, tracks, top_n)


def generate_genre_description(
    genre: str,
    metrics: pd.Series,
    feature_means: pd.Series,
) -> str:
    """根据五项特征均值生成可解释、可复现的标签画像描述。"""
    required = {"歌曲数量", "平均流行度", "舞蹈性", "能量", "愉悦度", "原声性", "节奏"}
    missing_metrics = {"歌曲数量", "平均流行度"} - set(metrics.index)
    missing_features = required - {"歌曲数量", "平均流行度"} - set(
        feature_means.index
    )
    if missing_metrics or missing_features:
        raise ValueError(
            "标签描述缺少字段："
            f"{sorted(missing_metrics | missing_features)}"
        )

    danceability = float(feature_means["舞蹈性"])
    energy = float(feature_means["能量"])
    valence = float(feature_means["愉悦度"])
    acousticness = float(feature_means["原声性"])
    tempo = float(feature_means["节奏"])

    dance_text = (
        "舞蹈性较强"
        if danceability >= 0.65
        else "舞蹈性较弱"
        if danceability <= 0.35
        else "舞蹈性适中"
    )
    energy_text = (
        "能量感突出"
        if energy >= 0.65
        else "整体较舒缓"
        if energy <= 0.35
        else "能量水平适中"
    )
    valence_text = (
        "情绪倾向明快积极"
        if valence >= 0.65
        else "情绪倾向低沉内敛"
        if valence <= 0.35
        else "情绪色彩较为平衡"
    )
    acoustic_text = (
        "原声元素较突出"
        if acousticness >= 0.65
        else "原声性较低"
        if acousticness <= 0.35
        else "原声性处于中等水平"
    )
    tempo_text = (
        "平均节奏较快"
        if tempo >= 130
        else "平均节奏较慢"
        if tempo <= 90
        else "平均节奏适中"
    )
    return (
        f"`{genre}` 标签在当前数据集中包含 {int(metrics['歌曲数量']):,} 首唯一歌曲，"
        f"平均流行度为 {float(metrics['平均流行度']):.1f}。其整体特征表现为"
        f"{energy_text}、{dance_text}、{valence_text}、{acoustic_text}，"
        f"{tempo_text}（约 {tempo:.1f} BPM）。"
    )


def build_genre_detail(
    df: pd.DataFrame,
    genre: str,
    *,
    popular_n: int = 10,
    typical_n: int = 10,
) -> dict[str, object]:
    """生成标签探索页所需的指标、画像、热门歌和典型歌。"""
    popular_n = _validate_positive_integer(popular_n, "popular_n")
    typical_n = _validate_positive_integer(typical_n, "typical_n")
    _require_columns(
        df,
        {
            *TRACK_COLUMNS,
            "track_genre",
            "duration_min",
            "explicit",
            *AUDIO_FEATURES,
        },
        "标签详情",
    )
    expanded = expand_track_genres(df)
    resolved = _resolve_genre(expanded, genre)
    mask = expanded["track_genre"].astype("string").str.casefold().eq(
        resolved.casefold()
    )
    tracks = (
        expanded.loc[mask]
        .drop_duplicates(subset="track_id", keep="first")
        .reset_index(drop=True)
    )
    if tracks.empty:
        raise ValueError(f"标签 {resolved} 没有可用歌曲")

    statistics = analyze_genres_comprehensively(df).loc[resolved]
    raw_profiles, normalized_profiles = _profile_tables(expanded)
    feature_means = raw_profiles.loc[resolved].rename(index=PROFILE_LABELS)
    radar_profile = normalized_profiles.loc[resolved].rename(index=PROFILE_LABELS)
    explicit_values = tracks["explicit"].astype("boolean")
    metrics = pd.Series(
        {
            "歌曲数量": int(statistics["歌曲数量"]),
            "平均流行度": float(statistics["平均流行度"]),
            "流行度中位数": float(statistics["流行度中位数"]),
            "流行度指数": float(statistics["流行度指数"]),
            "流行度排名": int(statistics["流行度排名"]),
            "流行度等级": str(statistics["流行度等级"]),
            "平均BPM": float(feature_means["节奏"]),
            "平均时长（分钟）": float(
                pd.to_numeric(tracks["duration_min"], errors="coerce").mean()
            ),
            "显式内容比例": float(explicit_values.mean()),
        }
    )
    popular_tracks = _select_popular_tracks(tracks, popular_n)
    typical_tracks = _select_typical_tracks(df, tracks, typical_n)
    return {
        "genre": resolved,
        "metrics": metrics,
        "feature_means": feature_means.round(3),
        "radar_profile": radar_profile.round(4),
        "description": generate_genre_description(
            resolved, metrics, feature_means
        ),
        "popular_tracks": popular_tracks,
        "typical_tracks": typical_tracks,
    }
