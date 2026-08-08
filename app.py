"""Spotify 流派画像与歌曲推荐系统的 Streamlit 应用入口。"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import analysis_service as analysis
import data_preprocessor as dp


APP_TITLE = "Spotify 流派画像与歌曲推荐系统"
DATASET_PATH = Path(__file__).resolve().with_name("dataset.csv")

MENU_ITEMS = (
    "🏠 首页",
    "🎸 标签探索",
    "✨ 智能推荐",
    "📊 数据分析",
    "ℹ️ 项目说明",
)


@st.cache_data(show_spinner=False)
def load_app_data(file_path: str) -> pd.DataFrame:
    """读取并预处理数据；相同文件在应用运行期间只处理一次。"""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"未找到数据文件：{path.name}。"
            "请将 dataset.csv 放在 app.py 所在的项目根目录。"
        )

    data = dp.preprocess_data(path)
    if data.empty:
        raise ValueError("数据预处理后没有可用歌曲，请检查 dataset.csv 的内容。")
    return data


def configure_page() -> None:
    """设置网页基本信息和项目的简洁深色视觉样式。"""
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="🎵",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] {
            border-right: 1px solid rgba(29, 185, 84, 0.25);
        }
        .app-kicker {
            color: #1db954;
            font-size: 0.9rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }
        .app-subtitle {
            color: #a9b3c1;
            margin-top: -0.55rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> str:
    """渲染五个固定菜单入口并返回当前选择。"""
    with st.sidebar:
        st.markdown("## 🎵 音乐推荐")
        st.caption("探索 114 个流派与场景标签")
        page = st.radio(
            "功能菜单",
            MENU_ITEMS,
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("基于 Spotify Tracks Dataset 的课程项目")
    return page


def _all_genres(data: pd.DataFrame) -> list[str]:
    """从一行一首歌曲的数据中取得排序后的全部标签。"""
    genres = data["track_genre"].explode().dropna().astype(str).unique()
    return sorted(genres, key=str.casefold)


@st.cache_data(show_spinner=False)
def prepare_analysis_results(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """缓存四项分析的结构化结果，页面重绘时不重复聚合全曲库。"""
    return {
        "genre_popularity": analysis.analyze_genre_popularity(data),
        "genre_profiles": analysis.analyze_genre_feature_profiles(data),
        "popularity_factors": analysis.analyze_popularity_factors(data),
        "explicit_popularity": analysis.analyze_explicit_popularity(data),
    }


def _show_figure(figure) -> None:
    """在 Streamlit 中显示 Figure，并及时释放 Matplotlib 资源。"""
    try:
        st.pyplot(figure, width="stretch", clear_figure=False)
    finally:
        plt.close(figure)


def render_home(data: pd.DataFrame) -> None:
    st.markdown('<p class="app-kicker">Welcome</p>', unsafe_allow_html=True)
    st.title(APP_TITLE)
    st.markdown(
        '<p class="app-subtitle">浏览音乐标签画像，并通过歌曲特征发现相似音乐。</p>',
        unsafe_allow_html=True,
    )

    genres = _all_genres(data)
    popularity = data["popularity"].dropna()
    popularity_range = (
        f"{int(popularity.min())}–{int(popularity.max())}"
        if not popularity.empty
        else "暂无数据"
    )

    column1, column2, column3 = st.columns(3)
    column1.metric("唯一歌曲", f"{len(data):,}")
    column2.metric("流派与场景标签", f"{len(genres):,}")
    column3.metric("流行度范围", popularity_range)

    st.subheader("开始探索")
    st.write(
        "请从左侧菜单进入标签探索、智能推荐或数据分析页面。"
        "当前版本已完成统一数据加载、数据分析页和五个菜单入口。"
    )


def render_genre_explorer(data: pd.DataFrame) -> None:
    st.title("🎸 标签探索")
    st.write("搜索并查看不同音乐流派、情绪和使用场景的数据画像。")

    genres = _all_genres(data)
    if not genres:
        st.warning("当前数据中没有可用的流派或场景标签。")
        return

    selected_genre = st.selectbox(
        "选择一个标签",
        genres,
        help="后续将在这里接入搜索、排序、标签画像与代表歌曲。",
    )
    st.info(
        f"已选择 `{selected_genre}`。标签统计、雷达图和代表歌曲将在后续阶段接入。"
    )


def render_recommendation(_: pd.DataFrame) -> None:
    st.title("✨ 智能推荐")
    st.write("根据种子歌曲、目标音频特征和临时喜爱歌曲获取推荐。")
    st.info("歌曲搜索、收藏画像、流派筛选和相似推荐将在后续阶段接入。")


def render_analytics(data: pd.DataFrame) -> None:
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
        st.subheader("哪些标签在数据集中的流行度指标较高？")
        st.write(
            "使用每个标签的 10% 截尾平均流行度作为流行度指数，减弱两端极端值"
            "对普通平均数的影响。"
        )
        popularity = results["genre_popularity"]
        top_popularity = popularity.head(15)
        leader = top_popularity.iloc[0]

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("最高标签", str(top_popularity.index[0]))
        metric2.metric("最高流行度指数", f"{leader['流行度指数']:.1f}")
        metric3.metric("该标签歌曲数", f"{int(leader['歌曲数量']):,}")

        _show_figure(analysis.plot_genre_popularity(popularity, top_n=15))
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

    with profile_tab:
        st.subheader("不同标签的音频特征有何差异？")
        st.write(
            "先计算标签的舞蹈性、能量、愉悦度、原声性和节奏均值，再将每个特征"
            "按全部标签均值做 Min-Max 标准化。"
        )
        profiles = results["genre_profiles"]
        genre_names = profiles.index.astype(str).tolist()
        selected_genre = st.selectbox(
            "雷达图标签",
            genre_names,
            index=genre_names.index("pop") if "pop" in genre_names else 0,
            key="analytics_radar_genre",
        )
        representative_defaults = analysis.select_representative_genres(
            profiles, n_genres=6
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
            _show_figure(
                analysis.plot_genre_radar(
                    profiles.loc[selected_genre], selected_genre
                )
            )
        with heatmap_column:
            if selected_heatmap_genres:
                heatmap_profiles = profiles.loc[selected_heatmap_genres]
                _show_figure(
                    analysis.plot_genre_feature_heatmap(heatmap_profiles)
                )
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

    with correlation_tab:
        st.subheader("哪些音频特征与歌曲流行度关联更明显？")
        st.write(
            "同时计算 Spearman 等级相关和 Pearson 线性相关，以比较单调关系与"
            "线性关系是否给出相近判断。"
        )
        factors = results["popularity_factors"]
        strongest_name = str(factors.index[0])
        strongest = factors.iloc[0]

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric(
            "绝对相关性最高特征",
            analysis.FEATURE_LABELS.get(strongest_name, strongest_name),
        )
        metric2.metric(
            "Spearman 系数", f"{strongest['Spearman相关系数']:.3f}"
        )
        metric3.metric("关联强度", str(strongest["关联强度"]))

        _show_figure(analysis.plot_popularity_factors(factors))
        factor_display = factors.reset_index().rename(
            columns={"index": "音频特征"}
        )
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

    with explicit_tab:
        st.subheader("显式内容歌曲的流行度分布是否不同？")
        st.write(
            "使用箱线图比较两组歌曲的中位数、四分位距和离群值，并用分组统计"
            "补充样本数和平均值。"
        )
        explicit_stats = results["explicit_popularity"]
        metric_columns = st.columns(len(explicit_stats))
        for metric_column, (label, row) in zip(
            metric_columns, explicit_stats.iterrows(), strict=False
        ):
            metric_column.metric(
                f"{label}平均流行度",
                f"{row['平均流行度']:.1f}",
                help=f"样本数：{int(row['歌曲数量']):,}",
            )

        _show_figure(analysis.plot_explicit_popularity_boxplot(data))
        st.dataframe(
            explicit_stats.reset_index(), width="stretch", hide_index=True
        )
        if {"显式内容", "非显式内容"} <= set(explicit_stats.index):
            difference = (
                explicit_stats.loc["显式内容", "平均流行度"]
                - explicit_stats.loc["非显式内容", "平均流行度"]
            )
            direction = "高" if difference > 0 else "低"
            st.info(
                f"当前数据中，显式内容歌曲的平均流行度比非显式内容歌曲"
                f" **{direction} {abs(difference):.1f} 分**。箱线图还应结合中位数和"
                "四分位区间判断差异是否只来自少量极端值。"
            )
        st.caption(
            "限制：这里只描述当前数据中的分布差异，不能推断显式内容导致歌曲"
            "流行度发生变化。两组样本数量不同，也可能影响直接比较。"
        )


def render_about(_: pd.DataFrame) -> None:
    st.title("ℹ️ 项目说明")
    st.write(
        "本项目使用 Spotify Tracks Dataset，采用基于音频特征的内容推荐方法，"
        "仅用于课程学习与数据分析演示。"
    )
    st.markdown(
        """
        - 数据文件：`dataset.csv`
        - 启动命令：`streamlit run app.py`
        - 当前阶段：数据预处理、推荐服务、四项分析、五张图表与数据分析页面
        """
    )


PAGE_RENDERERS = {
    MENU_ITEMS[0]: render_home,
    MENU_ITEMS[1]: render_genre_explorer,
    MENU_ITEMS[2]: render_recommendation,
    MENU_ITEMS[3]: render_analytics,
    MENU_ITEMS[4]: render_about,
}


def main() -> None:
    configure_page()
    selected_page = render_sidebar()

    try:
        with st.spinner("正在读取并预处理音乐数据，首次启动可能需要一些时间……"):
            data = load_app_data(str(DATASET_PATH))
    except FileNotFoundError as exc:
        st.error("无法启动数据功能")
        st.warning(str(exc))
        st.code("项目根目录/\n├── app.py\n└── dataset.csv", language="text")
        st.stop()
    except (OSError, pd.errors.ParserError, UnicodeError, ValueError) as exc:
        st.error("数据加载或预处理失败")
        st.warning(str(exc))
        st.caption("请检查 dataset.csv 是否完整，以及字段名称和数据格式是否正确。")
        st.stop()

    PAGE_RENDERERS[selected_page](data)


if __name__ == "__main__":
    main()
