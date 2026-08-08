"""课程项目的统计分析与 Matplotlib 图表服务。"""

from __future__ import annotations

from collections.abc import Iterable
from numbers import Integral

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import genre_service as gs


plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

POPULARITY_FEATURES = (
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

FEATURE_LABELS = {
    "danceability": "舞蹈性",
    "energy": "能量",
    "loudness": "响度",
    "speechiness": "语言性",
    "acousticness": "原声性",
    "instrumentalness": "器乐性",
    "liveness": "现场感",
    "valence": "愉悦度",
    "tempo": "节奏",
    "duration_min": "时长",
}

PROFILE_FEATURES = (
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "tempo",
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


def _unique_tracks(df: pd.DataFrame, required: Iterable[str]) -> pd.DataFrame:
    columns = {"track_id", *required}
    _require_columns(df, columns, "歌曲分析")
    return df.drop_duplicates(subset="track_id", keep="first").copy()


def analyze_genre_popularity(
    df: pd.DataFrame,
    top_n: int | None = None,
    trim_ratio: float = 0.1,
) -> pd.DataFrame:
    """返回按 10% 截尾平均流行度排序的标签统计。"""
    result = gs.analyze_genres_comprehensively(df, trim_ratio=trim_ratio)
    if result.empty:
        raise ValueError("标签流行度分析没有可用数据")
    if top_n is not None:
        result = result.head(_validate_positive_integer(top_n, "top_n"))
    return result.copy()


def analyze_genre_feature_profiles(
    df: pd.DataFrame,
    genres: str | Iterable[str] | None = None,
    *,
    normalize: bool = True,
) -> pd.DataFrame:
    """返回标签音频特征均值，可选按全部标签均值做 Min-Max 标准化。"""
    if not isinstance(normalize, bool):
        raise TypeError("normalize 必须是布尔值")
    _require_columns(
        df,
        {"track_id", "track_genre", *PROFILE_FEATURES},
        "标签特征分析",
    )
    expanded = gs.expand_track_genres(df)
    profiles = (
        expanded.groupby("track_genre", observed=True)[list(PROFILE_FEATURES)]
        .mean()
        .dropna(how="all")
    )
    if profiles.empty:
        raise ValueError("标签特征分析没有可用数据")

    profiles.index = profiles.index.astype(str)
    profiles = profiles.sort_index(key=lambda index: index.str.casefold())
    if normalize:
        minimum = profiles.min(axis=0)
        span = (profiles.max(axis=0) - minimum).replace(0, 1.0)
        profiles = (profiles - minimum) / span

    profiles = profiles.rename(columns=FEATURE_LABELS)
    if genres is not None:
        requested = [genres] if isinstance(genres, str) else list(genres)
        requested = list(dict.fromkeys(str(genre).strip() for genre in requested))
        requested = [genre for genre in requested if genre]
        if not requested:
            raise ValueError("genres 至少需要一个有效标签")
        missing = [genre for genre in requested if genre not in profiles.index]
        if missing:
            raise ValueError(f"没有找到标签：{missing}")
        profiles = profiles.loc[requested]
    return profiles.round(4)


def select_representative_genres(
    profiles: pd.DataFrame,
    n_genres: int = 6,
) -> list[str]:
    """用最远点策略选择特征差异较大的代表性标签。"""
    n_genres = _validate_positive_integer(n_genres, "n_genres")
    if profiles.empty:
        return []
    numeric = profiles.apply(pd.to_numeric, errors="coerce").dropna(how="any")
    if numeric.empty:
        return []
    if len(numeric) <= n_genres:
        return numeric.index.astype(str).tolist()

    matrix = numeric.to_numpy(dtype=float)
    center = matrix.mean(axis=0)
    selected = [int(np.argmax(np.linalg.norm(matrix - center, axis=1)))]
    while len(selected) < n_genres:
        distances = np.linalg.norm(
            matrix[:, None, :] - matrix[selected][None, :, :],
            axis=2,
        )
        nearest_selected = distances.min(axis=1)
        nearest_selected[selected] = -np.inf
        selected.append(int(np.argmax(nearest_selected)))
    return numeric.index[selected].astype(str).tolist()


def analyze_popularity_factors(df: pd.DataFrame) -> pd.DataFrame:
    """分析各音频特征与歌曲流行度之间的 Pearson、Spearman 相关性。"""
    data = _unique_tracks(df, {*POPULARITY_FEATURES, "popularity"})
    correlation_data = (
        data.loc[:, [*POPULARITY_FEATURES, "popularity"]]
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
    )
    if len(correlation_data) < 2:
        raise ValueError("相关性分析至少需要 2 首具有完整数值特征的歌曲")

    spearman = correlation_data.corr(method="spearman")["popularity"].drop(
        "popularity"
    )
    pearson = correlation_data.corr(method="pearson")["popularity"].drop(
        "popularity"
    )
    result = pd.DataFrame(
        {
            "Spearman相关系数": spearman,
            "Pearson相关系数": pearson,
        }
    )
    result["相关系数绝对值"] = result["Spearman相关系数"].abs()
    result["关联方向"] = result["Spearman相关系数"].map(
        lambda value: (
            "正相关"
            if value > 0
            else "负相关"
            if value < 0
            else "无明显相关"
        )
    )

    def classify_strength(value: float) -> str:
        value = abs(value)
        if pd.isna(value):
            return "无法计算"
        if value < 0.1:
            return "很弱"
        if value < 0.3:
            return "弱"
        if value < 0.5:
            return "中等"
        return "强"

    result["关联强度"] = result["Spearman相关系数"].map(classify_strength)
    return result.sort_values("相关系数绝对值", ascending=False).round(4)


def _coerce_explicit(series: pd.Series) -> pd.Series:
    if str(series.dtype) == "boolean" or series.dtype == bool:
        return series.astype("boolean")
    normalized = series.astype("string").str.strip().str.casefold()
    return normalized.map(
        {
            "true": True,
            "1": True,
            "yes": True,
            "false": False,
            "0": False,
            "no": False,
        }
    ).astype("boolean")


def _explicit_popularity_values(df: pd.DataFrame) -> dict[str, pd.Series]:
    data = _unique_tracks(df, {"explicit", "popularity"})
    prepared = pd.DataFrame(
        {
            "explicit": _coerce_explicit(data["explicit"]),
            "popularity": pd.to_numeric(data["popularity"], errors="coerce"),
        }
    ).dropna()
    groups = {}
    for explicit, label in ((False, "非显式内容"), (True, "显式内容")):
        values = prepared.loc[prepared["explicit"].eq(explicit), "popularity"]
        if not values.empty:
            groups[label] = values.astype(float)
    if not groups:
        raise ValueError("显式内容分析没有可用数据")
    return groups


def analyze_explicit_popularity(df: pd.DataFrame) -> pd.DataFrame:
    """比较显式与非显式内容歌曲的流行度分布统计。"""
    rows = []
    for label, values in _explicit_popularity_values(df).items():
        rows.append(
            {
                "内容类型": label,
                "歌曲数量": int(values.size),
                "平均流行度": values.mean(),
                "流行度中位数": values.median(),
                "第一四分位数": values.quantile(0.25),
                "第三四分位数": values.quantile(0.75),
                "流行度标准差": values.std(),
            }
        )
    return pd.DataFrame(rows).set_index("内容类型").round(3)


def plot_genre_popularity(
    result: pd.DataFrame,
    top_n: int = 15,
) -> Figure:
    """绘制流行度指数最高标签的横向柱状图。"""
    top_n = _validate_positive_integer(top_n, "top_n")
    if "流行度指数" not in result.columns:
        raise ValueError("标签流行度图缺少字段：['流行度指数']")
    plot_data = result.head(top_n).sort_values("流行度指数", ascending=True)
    if plot_data.empty:
        raise ValueError("标签流行度图没有可用数据")

    figure, axis = plt.subplots(figsize=(10, max(5.5, len(plot_data) * 0.38)))
    bars = axis.barh(
        plot_data.index.astype(str),
        plot_data["流行度指数"].astype(float),
        color="#1DB954",
        alpha=0.88,
    )
    axis.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    axis.set_title(f"数据集内流行度指数最高的 {len(plot_data)} 个标签")
    axis.set_xlabel("流行度指数（10% 截尾平均值，0–100）")
    axis.set_ylabel("流派或场景标签")
    axis.grid(axis="x", alpha=0.22)
    axis.set_axisbelow(True)
    figure.tight_layout()
    return figure


def plot_genre_radar(profile: pd.Series, genre: str) -> Figure:
    """绘制单个标签的标准化音频特征雷达图。"""
    if not isinstance(profile, pd.Series) or profile.empty:
        raise ValueError("雷达图需要一行非空标签特征")
    values = pd.to_numeric(profile, errors="coerce")
    if values.isna().any() or len(values) < 3:
        raise ValueError("雷达图至少需要 3 个有效数值特征")
    values = values.clip(0, 1).to_numpy(dtype=float)
    labels = profile.index.astype(str).tolist()
    angles = np.linspace(0, 2 * np.pi, len(values), endpoint=False)
    closed_values = np.r_[values, values[0]]
    closed_angles = np.r_[angles, angles[0]]

    figure, axis = plt.subplots(figsize=(7, 6), subplot_kw={"polar": True})
    axis.plot(
        closed_angles,
        closed_values,
        color="#1DB954",
        linewidth=2.2,
        marker="o",
        label=str(genre),
    )
    axis.fill(closed_angles, closed_values, color="#1DB954", alpha=0.22)
    axis.set_xticks(angles, labels)
    axis.set_ylim(0, 1)
    axis.set_yticks([0.25, 0.5, 0.75, 1.0])
    axis.set_yticklabels(["0.25", "0.50", "0.75", "1.00"])
    axis.set_title(f"{genre} 标签音频特征画像（标准化）", pad=22)
    axis.legend(loc="upper right", bbox_to_anchor=(1.18, 1.12))
    axis.grid(alpha=0.3)
    figure.text(
        0.5,
        0.02,
        "数值表示该特征在全部标签平均值中的 Min-Max 标准化位置",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    return figure


def plot_genre_feature_heatmap(profiles: pd.DataFrame) -> Figure:
    """绘制多个代表性标签的标准化音频特征热力图。"""
    if not isinstance(profiles, pd.DataFrame) or profiles.empty:
        raise ValueError("热力图需要非空标签特征表")
    numeric = profiles.apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise ValueError("热力图特征必须是有效数值")

    figure, axis = plt.subplots(
        figsize=(9, max(4.5, len(numeric) * 0.58))
    )
    image = axis.imshow(
        numeric.to_numpy(dtype=float),
        aspect="auto",
        cmap="YlGn",
        vmin=0,
        vmax=1,
    )
    axis.set_xticks(np.arange(len(numeric.columns)), numeric.columns)
    axis.set_yticks(np.arange(len(numeric.index)), numeric.index.astype(str))
    axis.set_xlabel("音频特征")
    axis.set_ylabel("流派或场景标签")
    axis.set_title("代表性标签的标准化音频特征对比")
    for row in range(len(numeric.index)):
        for column in range(len(numeric.columns)):
            value = float(numeric.iat[row, column])
            axis.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.62 else "#202020",
                fontsize=8,
            )
    colorbar = figure.colorbar(image, ax=axis, pad=0.02)
    colorbar.set_label("标准化特征均值（0–1）")
    figure.tight_layout()
    return figure


def plot_popularity_factors(result: pd.DataFrame) -> Figure:
    """绘制音频特征与流行度的 Spearman、Pearson 相关系数。"""
    required = {"Spearman相关系数", "Pearson相关系数"}
    missing = required - set(result.columns)
    if missing:
        raise ValueError(f"相关性图缺少字段：{sorted(missing)}")
    plot_data = result.dropna(subset=list(required)).copy()
    if plot_data.empty:
        raise ValueError("相关性图没有可用数据")
    plot_data = plot_data.assign(
        _order=plot_data["Spearman相关系数"].abs()
    ).sort_values("_order", ascending=True)
    labels = [FEATURE_LABELS.get(str(name), str(name)) for name in plot_data.index]
    positions = np.arange(len(plot_data))

    figure, axis = plt.subplots(figsize=(10, 6.5))
    height = 0.36
    axis.barh(
        positions - height / 2,
        plot_data["Spearman相关系数"],
        height=height,
        color="#1DB954",
        label="Spearman",
    )
    axis.barh(
        positions + height / 2,
        plot_data["Pearson相关系数"],
        height=height,
        color="#4C78A8",
        label="Pearson",
    )
    axis.set_yticks(positions, labels)
    axis.axvline(0, color="#222222", linewidth=0.9)
    axis.set_title("音频特征与歌曲流行度的相关性")
    axis.set_xlabel("相关系数（-1 至 1）")
    axis.set_ylabel("音频特征")
    axis.legend(title="相关方法")
    axis.grid(axis="x", alpha=0.22)
    axis.set_axisbelow(True)
    figure.tight_layout()
    return figure


def plot_explicit_popularity_boxplot(df: pd.DataFrame) -> Figure:
    """绘制显式与非显式内容歌曲的流行度箱线图。"""
    groups = _explicit_popularity_values(df)
    labels = list(groups)
    values = [groups[label].to_numpy(dtype=float) for label in labels]

    figure, axis = plt.subplots(figsize=(8.5, 5.8))
    boxplot = axis.boxplot(
        values,
        tick_labels=labels,
        patch_artist=True,
        widths=0.55,
        showmeans=True,
        meanprops={
            "marker": "D",
            "markerfacecolor": "#F2C14E",
            "markeredgecolor": "#333333",
            "markersize": 6,
        },
        medianprops={"color": "#D1495B", "linewidth": 2},
    )
    colors = ["#4C78A8", "#E45756"]
    for patch, color in zip(boxplot["boxes"], colors, strict=False):
        patch.set_facecolor(color)
        patch.set_alpha(0.72)

    axis.set_title("显式与非显式内容歌曲的流行度分布")
    axis.set_xlabel("内容类型")
    axis.set_ylabel("歌曲流行度（0–100）")
    axis.set_ylim(-2, 102)
    axis.grid(axis="y", alpha=0.22)
    axis.set_axisbelow(True)
    axis.legend(
        handles=[
            Line2D([0], [0], color="#D1495B", linewidth=2, label="中位数"),
            Line2D(
                [0],
                [0],
                marker="D",
                color="none",
                markerfacecolor="#F2C14E",
                markeredgecolor="#333333",
                label="平均值",
            ),
        ],
        loc="upper right",
    )
    figure.tight_layout()
    return figure
