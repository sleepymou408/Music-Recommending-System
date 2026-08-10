"""数据分析页。"""

import pandas as pd
import streamlit as st

import analysis_service as analysis
from app_cache import prepare_analysis_results
from app_helpers import show_figure


def _render_genre_popularity(popularity: pd.DataFrame) -> None:
    """展示标签流行度排行分析。"""
    st.subheader("哪些标签在数据集中的流行度指标较高？")
    st.write(
        "使用每个标签的 10% 截尾平均流行度作为流行度指数，减弱两端极端值"
        "对普通平均数的影响。"
    )
    top_popularity = popularity.head(15)
    leader = top_popularity.iloc[0]

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("最高标签", str(top_popularity.index[0]))
    metric2.metric("最高流行度指数", f"{leader['流行度指数']:.1f}")
    metric3.metric("该标签歌曲数", f"{int(leader['歌曲数量']):,}")

    show_figure(analysis.plot_genre_popularity(popularity, top_n=15))
    display = (
        top_popularity.reset_index()
        .rename(columns={"track_genre": "标签"})
        .loc[
            :,
            [
                "标签",
                "歌曲数量",
                "平均流行度",
                "流行度中位数",
                "截尾平均流行度",
                "流行度排名",
            ],
        ]
    )
    st.dataframe(display, width="stretch", hide_index=True)
    st.success(
        f"在当前数据集中，`{top_popularity.index[0]}` 的截尾平均流行度最高。"
        "截尾均值与中位数一起展示，可以避免只凭少量极端热门歌曲判断整个标签。"
    )
    st.caption(
        "限制：这是静态 Spotify Tracks Dataset 内部比较，不代表实时排行榜，"
        "也不能反映平台全部歌曲或当前用户偏好。"
    )


def _render_genre_profiles(profiles: pd.DataFrame) -> None:
    """展示标签雷达图和代表性标签热力图。"""
    st.subheader("不同标签的音频特征有何差异？")
    st.write(
        "先计算标签的舞蹈性、能量、愉悦度、原声性和节奏均值，再将每个特征"
        "按全部标签均值做 Min-Max 标准化。"
    )
    genre_names = profiles.index.astype(str).tolist()
    selected_genre = st.selectbox(
        "雷达图标签",
        genre_names,
        index=genre_names.index("pop") if "pop" in genre_names else 0,
        key="analytics_radar_genre",
    )
    representative_defaults = analysis.select_representative_genres(
        profiles,
        n_genres=6,
    )
    selected_heatmap_genres = st.multiselect(
        "热力图标签（建议选择 2–8 个）",
        genre_names,
        default=representative_defaults,
        max_selections=8,
        key="analytics_heatmap_genres",
    )

    radar_column, heatmap_column = st.columns([0.9, 1.15])
    with radar_column:
        show_figure(
            analysis.plot_genre_radar(
                profiles.loc[selected_genre],
                selected_genre,
            )
        )
    with heatmap_column:
        if selected_heatmap_genres:
            heatmap_profiles = profiles.loc[selected_heatmap_genres]
            show_figure(analysis.plot_genre_feature_heatmap(heatmap_profiles))
        else:
            st.warning("请至少选择一个标签以生成热力图。")

    selected_profile = profiles.loc[selected_genre]
    strongest_feature = str(selected_profile.idxmax())
    weakest_feature = str(selected_profile.idxmin())
    st.info(
        f"`{selected_genre}` 相对全部标签均值最突出的特征是"
        f" **{strongest_feature}**，相对较低的是 **{weakest_feature}**。"
        "热力图用于横向比较多个标签，雷达图用于观察单个标签的整体轮廓。"
    )
    st.caption(
        "限制：标准化值表达标签之间的相对位置，不是原始音频单位；"
        "标签来自数据集分类，也包含 sleep、study 等使用场景。"
    )


def _render_popularity_factors(factors: pd.DataFrame) -> None:
    """展示音频特征与流行度相关性分析。"""
    st.subheader("哪些音频特征与歌曲流行度关联更明显？")
    st.write(
        "同时计算 Spearman 等级相关和 Pearson 线性相关，以比较单调关系与"
        "线性关系是否给出相近判断。"
    )
    strongest_name = str(factors.index[0])
    strongest = factors.iloc[0]

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric(
        "绝对相关性最高特征",
        analysis.FEATURE_LABELS.get(strongest_name, strongest_name),
    )
    metric2.metric(
        "Spearman 系数",
        f"{strongest['Spearman相关系数']:.3f}",
    )
    metric3.metric("关联强度", str(strongest["关联强度"]))

    show_figure(analysis.plot_popularity_factors(factors))
    factor_display = factors.reset_index().rename(columns={"index": "音频特征"})
    factor_display["音频特征"] = factor_display["音频特征"].map(
        lambda value: analysis.FEATURE_LABELS.get(str(value), str(value))
    )
    st.dataframe(factor_display, width="stretch", hide_index=True)
    st.info(
        f"当前绝对 Spearman 相关性最高的是 **{analysis.FEATURE_LABELS.get(strongest_name, strongest_name)}**，"
        f"方向为 **{strongest['关联方向']}**，强度为 **{strongest['关联强度']}**。"
        "两种相关系数均应结合数值大小解读，而不只看正负方向。"
    )
    st.caption(
        "限制：相关关系不表示因果关系。流行度还会受到发布时间、歌手影响力、"
        "营销和平台用户结构等数据集中未记录的因素影响。"
    )


def _render_explicit_popularity(
    data: pd.DataFrame,
    explicit_stats: pd.DataFrame,
) -> None:
    """展示显式与非显式内容歌曲的流行度比较。"""
    st.subheader("显式内容歌曲的流行度分布是否不同？")
    st.write(
        "使用箱线图比较两组歌曲的中位数、四分位距和离群值，并用分组统计"
        "补充样本数和平均值。"
    )
    metric_columns = st.columns(len(explicit_stats))
    for metric_column, (label, row) in zip(
        metric_columns,
        explicit_stats.iterrows(),
        strict=False,
    ):
        metric_column.metric(
            f"{label}平均流行度",
            f"{row['平均流行度']:.1f}",
            help=f"样本数：{int(row['歌曲数量']):,}",
        )

    show_figure(analysis.plot_explicit_popularity_boxplot(data))
    st.dataframe(
        explicit_stats.reset_index(),
        width="stretch",
        hide_index=True,
    )
    if {"显式内容", "非显式内容"} <= set(explicit_stats.index):
        difference = (
            explicit_stats.loc["显式内容", "平均流行度"]
            - explicit_stats.loc["非显式内容", "平均流行度"]
        )
        direction = "高" if difference > 0 else "低"
        st.info(
            "当前数据中，显式内容歌曲的平均流行度比非显式内容歌曲"
            f" **{direction} {abs(difference):.1f} 分**。箱线图还应结合中位数和"
            "四分位区间判断差异是否只来自少量极端值。"
        )
    st.caption(
        "限制：这里只描述当前数据中的分布差异，不能推断显式内容导致歌曲"
        "流行度发生变化。两组样本数量不同，也可能影响直接比较。"
    )


def render_analytics(data: pd.DataFrame) -> None:
    """渲染四项分析及五张图表。"""
    st.title("📊 数据分析")
    st.write(
        "通过四项分析和五张图表观察标签流行度、音频特征差异、"
        "特征相关性与显式内容歌曲的流行度分布。"
    )
    st.caption(
        "分析基于预处理后的一行一首唯一歌曲数据；标签分析会把多标签歌曲分别计入"
        "其所属标签。所有结论只描述当前静态数据集。"
    )

    try:
        with st.spinner("正在计算统计结果……"):
            results = prepare_analysis_results(data)
    except (TypeError, ValueError) as exc:
        st.error("无法生成数据分析结果")
        st.warning(str(exc))
        return

    popularity_tab, profile_tab, correlation_tab, explicit_tab = st.tabs(
        [
            "① 标签流行度",
            "② 标签特征画像",
            "③ 特征与流行度",
            "④ 显式内容比较",
        ]
    )

    with popularity_tab:
        _render_genre_popularity(results["genre_popularity"])
    with profile_tab:
        _render_genre_profiles(results["genre_profiles"])
    with correlation_tab:
        _render_popularity_factors(results["popularity_factors"])
    with explicit_tab:
        _render_explicit_popularity(data, results["explicit_popularity"])
