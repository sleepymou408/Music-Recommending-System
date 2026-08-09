"""Spotify 流派画像与歌曲推荐系统的 Streamlit 应用入口。"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import analysis_service as analysis
import data_preprocessor as dp
import genre_service as genres
import music_recommender as recommender
import search_service as search_service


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


@st.cache_data(show_spinner=False)
def _all_genres(data: pd.DataFrame) -> list[str]:
    """从一行一首歌曲的数据中取得排序后的全部标签。"""
    return genres.list_genres(data)


@st.cache_data(show_spinner=False)
def prepare_genre_detail(data: pd.DataFrame, genre: str) -> dict[str, object]:
    """缓存单个标签的统计画像与代表歌曲，避免页面重绘时重复计算。"""
    return genres.build_genre_detail(data, genre)


@st.cache_resource(show_spinner=False)
def prepare_recommendation_index(
    data: pd.DataFrame,
) -> recommender.RecommendationIndex:
    """缓存全曲库标准化索引，重复推荐时只计算相似度和筛选。"""
    return recommender.build_recommendation_index(data)


@st.cache_data(show_spinner=False)
def search_catalog(
    data: pd.DataFrame,
    query: str,
    top_n: int = 10,
) -> pd.DataFrame:
    """缓存歌曲搜索结果，避免重复输入相同关键词时扫描整个曲库。"""
    return search_service.search(data, query, top_n=top_n)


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


def _format_genres(value: object) -> str:
    """将单标签或多标签值转换为适合表格展示的文本。"""
    if isinstance(value, (tuple, list, set, frozenset)):
        return "、".join(str(genre) for genre in value)
    if value is None or value is pd.NA:
        return ""
    return str(value)


def _tracks_for_ids(data: pd.DataFrame, track_ids: list[str]) -> pd.DataFrame:
    """按给定 ID 顺序取得唯一歌曲；已经失效的 ID 会被忽略。"""
    if not track_ids:
        return data.iloc[0:0].copy()
    lookup = data.drop_duplicates(subset="track_id", keep="first").set_index(
        "track_id", drop=False
    )
    available_ids = [
        track_id for track_id in track_ids if track_id in lookup.index
    ]
    if not available_ids:
        return data.iloc[0:0].copy()
    return lookup.loc[available_ids].reset_index(drop=True)


def _track_option_labels(tracks: pd.DataFrame) -> dict[str, str]:
    """生成包含歌名、歌手与专辑的选择器标签，避免同名歌曲混淆。"""
    return {
        str(row.track_id): (
            f"{row.track_name} — {row.artists}《{row.album_name}》"
        )
        for row in tracks.itertuples(index=False)
    }


def _track_display(frame: pd.DataFrame) -> pd.DataFrame:
    """将搜索或推荐结果转换为统一中文展示表。"""
    display = frame.copy()
    if "track_genre" in display.columns:
        display["track_genre"] = display["track_genre"].map(_format_genres)
    display = display.rename(
        columns={
            "track_name": "歌名",
            "artists": "歌手",
            "album_name": "专辑",
            "track_genre": "标签",
            "popularity": "流行度",
            "track_id": "歌曲 ID",
        }
    )
    preferred = [
        "歌名",
        "歌手",
        "专辑",
        "标签",
        "流行度",
        "匹配方式",
        "匹配度",
        "音频相似度",
        "流派相似度",
        "喜爱相似度",
        "歌曲 ID",
    ]
    return display.loc[:, [column for column in preferred if column in display]]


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
        "当前版本已完成统一数据加载、标签探索、智能推荐、数据分析和五个菜单入口。"
    )


def render_genre_explorer(data: pd.DataFrame) -> None:
    st.title("🎸 标签探索")
    st.write("选择音乐流派、情绪或使用场景标签，查看它的数据画像和代表歌曲。")
    st.caption(
        "统计基于预处理后的一行一首唯一歌曲数据；多标签歌曲会分别计入其所属标签。"
    )

    genre_names = _all_genres(data)
    if not genre_names:
        st.warning("当前数据中没有可用的流派或场景标签。")
        return

    selected_genre = st.selectbox(
        "选择一个标签",
        genre_names,
        index=genre_names.index("rock") if "rock" in genre_names else 0,
        help="支持流派、情绪和使用场景标签；可输入文字快速搜索。",
        key="genre_explorer_genre",
    )

    try:
        with st.spinner(f"正在生成 {selected_genre} 标签画像……"):
            detail = prepare_genre_detail(data, selected_genre)
    except (TypeError, ValueError) as exc:
        st.error("无法生成标签探索结果")
        st.warning(str(exc))
        return

    metrics = detail["metrics"]
    metric_columns = st.columns(5)
    metric_columns[0].metric("歌曲数量", f"{int(metrics['歌曲数量']):,}")
    metric_columns[1].metric("平均流行度", f"{metrics['平均流行度']:.1f}")
    metric_columns[2].metric(
        "流行度排名", f"{int(metrics['流行度排名'])}/{len(genre_names)}"
    )
    metric_columns[3].metric("平均节奏", f"{metrics['平均BPM']:.1f} BPM")
    metric_columns[4].metric(
        "显式内容比例", f"{metrics['显式内容比例']:.1%}"
    )

    st.info(str(detail["description"]))

    radar_column, feature_column = st.columns([1.15, 0.85])
    with radar_column:
        st.subheader("标签音频画像")
        _show_figure(
            analysis.plot_genre_radar(
                detail["radar_profile"], str(detail["genre"])
            )
        )
        st.caption(
            "雷达图为各标签之间的 Min-Max 相对值；越靠外表示该特征在全部标签中相对越高。"
        )
    with feature_column:
        st.subheader("原始特征均值")
        feature_display = (
            detail["feature_means"]
            .rename_axis("音频特征")
            .rename("标签平均值")
            .reset_index()
        )
        st.dataframe(
            feature_display,
            width="stretch",
            hide_index=True,
            column_config={
                "标签平均值": st.column_config.NumberColumn(format="%.3f")
            },
        )
        st.write(
            f"平均时长 **{metrics['平均时长（分钟）']:.2f} 分钟**；"
            f"流行度中位数 **{metrics['流行度中位数']:.1f}**；"
            f"当前流行度等级为 **{metrics['流行度等级']}**。"
        )

    popular_tab, typical_tab = st.tabs(["🔥 最热门歌曲", "🎯 最典型歌曲"])
    with popular_tab:
        popular_tracks = detail["popular_tracks"].rename(
            columns={
                "track_name": "歌名",
                "artists": "歌手",
                "album_name": "专辑",
                "popularity": "流行度",
                "track_id": "歌曲 ID",
            }
        )
        st.write("按标签内歌曲的 Spotify 流行度从高到低排列。")
        st.dataframe(
            popular_tracks.loc[
                :, ["歌名", "歌手", "专辑", "流行度", "歌曲 ID"]
            ],
            width="stretch",
            hide_index=True,
        )
        if len(popular_tracks) < 10:
            st.caption(f"该标签仅有 {len(popular_tracks)} 首可用歌曲，因此全部列出。")

    with typical_tab:
        typical_tracks = detail["typical_tracks"].rename(
            columns={
                "track_name": "歌名",
                "artists": "歌手",
                "album_name": "专辑",
                "popularity": "流行度",
                "track_id": "歌曲 ID",
            }
        )
        st.write(
            "对八项音频特征按全曲库标准化后，选择最接近该标签特征中心的歌曲；"
            "典型度越高，越能代表该标签的整体声音。"
        )
        st.dataframe(
            typical_tracks.loc[
                :, ["歌名", "歌手", "专辑", "流行度", "典型度", "歌曲 ID"]
            ],
            width="stretch",
            hide_index=True,
            column_config={
                "典型度": st.column_config.ProgressColumn(
                    min_value=0,
                    max_value=100,
                    format="%.1f",
                )
            },
        )
        if len(typical_tracks) < 10:
            st.caption(f"该标签仅有 {len(typical_tracks)} 首可用歌曲，因此全部列出。")


def render_recommendation(data: pd.DataFrame) -> None:
    st.title("✨ 智能推荐")
    st.write(
        "搜索并选择一首种子歌曲，再通过音频特征、标签和临时喜爱歌曲发现相似音乐。"
    )
    st.caption(
        "推荐结果来自当前静态数据集；同歌手同歌名的跨专辑版本只保留流行度最高的一首，"
        "不包含实时播放数据。"
    )

    st.session_state.setdefault("recommendation_search_results", None)
    st.session_state.setdefault("recommendation_seed_track_id", None)
    st.session_state.setdefault("recommendation_favorite_ids", [])
    st.session_state.setdefault("recommendation_results", None)
    st.session_state.setdefault("recommendation_context", None)
    st.session_state.setdefault("recommendation_feedback", None)

    st.subheader("1. 搜索歌曲")
    with st.form("recommendation_search_form"):
        query = st.text_input(
            "输入歌曲 ID、歌名或歌手名",
            placeholder="例如：I Ain't Worried、Taylor Swift 或 Spotify track_id",
            key="recommendation_query",
        )
        search_submitted = st.form_submit_button(
            "搜索",
            type="primary",
            width="stretch",
        )

    if search_submitted:
        if not query.strip():
            st.session_state["recommendation_search_results"] = search_catalog(
                data, ""
            )
            st.session_state["recommendation_feedback"] = (
                "warning",
                "请输入歌曲 ID、歌名或歌手名后再搜索。",
            )
        else:
            try:
                search_results = search_catalog(data, query, top_n=10)
            except (TypeError, ValueError) as exc:
                st.session_state["recommendation_search_results"] = None
                st.session_state["recommendation_feedback"] = (
                    "error",
                    f"搜索失败：{exc}",
                )
            else:
                st.session_state[
                    "recommendation_search_results"
                ] = search_results
                if search_results.empty:
                    st.session_state["recommendation_feedback"] = (
                        "warning",
                        f"没有找到与“{query.strip()}”匹配的歌曲，请尝试更短的关键词或歌曲 ID。",
                    )
                else:
                    st.session_state["recommendation_feedback"] = (
                        "success",
                        f"找到 {len(search_results)} 条结果，请确认歌手和专辑后选择歌曲。",
                    )

    feedback = st.session_state["recommendation_feedback"]
    if feedback is not None:
        feedback_type, feedback_text = feedback
        getattr(st, feedback_type)(feedback_text)

    search_results = st.session_state["recommendation_search_results"]
    if isinstance(search_results, pd.DataFrame) and not search_results.empty:
        st.dataframe(
            _track_display(search_results),
            width="stretch",
            hide_index=True,
        )
        option_labels = _track_option_labels(search_results)
        option_ids = search_results["track_id"].astype(str).tolist()
        if st.session_state.get("recommendation_search_choice") not in option_ids:
            st.session_state["recommendation_search_choice"] = option_ids[0]
        selected_search_id = st.selectbox(
            "从搜索结果中选择歌曲",
            option_ids,
            format_func=lambda track_id: option_labels[track_id],
            key="recommendation_search_choice",
        )

        seed_button_column, favorite_button_column = st.columns(2)
        if seed_button_column.button(
            "设为种子歌曲",
            type="primary",
            width="stretch",
            key="set_recommendation_seed",
        ):
            st.session_state["recommendation_seed_track_id"] = selected_search_id
            st.session_state["recommendation_results"] = None
            st.session_state["recommendation_context"] = None
            st.success(f"已将 {option_labels[selected_search_id]} 设为种子歌曲。")

        if favorite_button_column.button(
            "加入临时喜爱",
            width="stretch",
            key="add_recommendation_favorite",
        ):
            favorite_ids = list(st.session_state["recommendation_favorite_ids"])
            if selected_search_id in favorite_ids:
                st.info("这首歌已经在临时喜爱列表中。")
            else:
                favorite_ids.append(selected_search_id)
                st.session_state["recommendation_favorite_ids"] = favorite_ids
                st.session_state["recommendation_results"] = None
                st.session_state["recommendation_context"] = None
                st.success(
                    f"已将 {option_labels[selected_search_id]} 加入临时喜爱。"
                )

    seed_track_id = st.session_state["recommendation_seed_track_id"]
    seed_rows = _tracks_for_ids(data, [seed_track_id] if seed_track_id else [])
    if seed_track_id and seed_rows.empty:
        st.session_state["recommendation_seed_track_id"] = None
        seed_track_id = None

    st.subheader("2. 种子歌曲与临时喜爱")
    if seed_track_id is None:
        st.info("请先搜索歌曲，并点击“设为种子歌曲”。")
    else:
        seed = seed_rows.iloc[0]
        st.success(
            f"当前种子歌曲：**{seed['track_name']}** — {seed['artists']}，"
            f"专辑《{seed['album_name']}》，标签：{_format_genres(seed['track_genre'])}。"
        )

    favorite_ids = [
        str(track_id)
        for track_id in st.session_state["recommendation_favorite_ids"]
    ]
    favorite_rows = _tracks_for_ids(data, favorite_ids)
    valid_favorite_ids = favorite_rows["track_id"].astype(str).tolist()
    if valid_favorite_ids != favorite_ids:
        st.session_state["recommendation_favorite_ids"] = valid_favorite_ids
        favorite_ids = valid_favorite_ids

    with st.expander(
        f"临时喜爱歌曲（{len(favorite_ids)}）",
        expanded=bool(favorite_ids),
    ):
        st.caption(
            "喜爱列表只保存在当前浏览器会话中，不会写入数据集；"
            "当前种子歌不会参与其自身的喜爱画像。"
        )
        if favorite_rows.empty:
            st.info("还没有临时喜爱歌曲，可以从上方搜索结果中添加。")
        else:
            favorite_labels = _track_option_labels(favorite_rows)
            remove_ids = st.multiselect(
                "选择要移除的歌曲",
                valid_favorite_ids,
                format_func=lambda track_id: favorite_labels[track_id],
                key="recommendation_favorites_to_remove",
            )
            if st.button(
                "移除所选歌曲",
                disabled=not remove_ids,
                key="remove_recommendation_favorites",
            ):
                removed = set(remove_ids)
                favorite_ids = [
                    track_id
                    for track_id in favorite_ids
                    if track_id not in removed
                ]
                st.session_state["recommendation_favorite_ids"] = favorite_ids
                st.session_state["recommendation_results"] = None
                st.session_state["recommendation_context"] = None
                favorite_rows = _tracks_for_ids(data, favorite_ids)
                st.success(f"已移除 {len(removed)} 首临时喜爱歌曲。")
            if not favorite_rows.empty:
                st.dataframe(
                    _track_display(favorite_rows),
                    width="stretch",
                    hide_index=True,
                )

    st.subheader("3. 设置筛选并生成推荐")
    if seed_track_id is not None:
        with st.form("recommendation_filter_form"):
            filter_column, option_column = st.columns(2)
            with filter_column:
                selected_genres = st.multiselect(
                    "限定标签（可不选）",
                    _all_genres(data),
                    help="候选歌曲只要包含任意一个已选标签即可保留。",
                    key="recommendation_genres",
                )
                min_popularity = st.slider(
                    "最低流行度",
                    min_value=0,
                    max_value=100,
                    value=0,
                    step=5,
                    key="recommendation_min_popularity",
                )
            with option_column:
                exclude_explicit = st.checkbox(
                    "排除显式内容歌曲",
                    value=False,
                    key="recommendation_exclude_explicit",
                )
                top_n = st.select_slider(
                    "推荐数量",
                    options=[10, 20, 30, 40, 50],
                    value=30,
                    key="recommendation_top_n",
                )
            recommend_submitted = st.form_submit_button(
                "生成推荐",
                type="primary",
                width="stretch",
            )

        if recommend_submitted:
            favorite_rows = _tracks_for_ids(data, favorite_ids)
            favorites = favorite_rows if not favorite_rows.empty else None
            try:
                with st.spinner("正在构建推荐索引并计算全曲库相似度……"):
                    recommendation_index = prepare_recommendation_index(data)
                    recommendations = recommender.recommend_similar_songs(
                        recommendation_index,
                        seed_track_id,
                        top_n=top_n,
                        genres=selected_genres,
                        exclude_explicit=exclude_explicit,
                        min_popularity=min_popularity,
                        favorites=favorites,
                    )
            except (TypeError, ValueError) as exc:
                st.session_state["recommendation_results"] = None
                st.session_state["recommendation_context"] = None
                st.error("无法生成推荐结果")
                st.warning(str(exc))
            else:
                st.session_state["recommendation_results"] = recommendations
                st.session_state["recommendation_context"] = {
                    "seed_track_id": seed_track_id,
                    "top_n": top_n,
                    "genres": tuple(selected_genres),
                    "exclude_explicit": exclude_explicit,
                    "min_popularity": min_popularity,
                    "favorite_ids": tuple(favorite_ids),
                }
    else:
        st.warning("选择种子歌曲后，推荐筛选选项会显示在这里。")

    recommendations = st.session_state["recommendation_results"]
    context = st.session_state["recommendation_context"]
    if isinstance(recommendations, pd.DataFrame):
        st.subheader("4. 推荐结果")
        if recommendations.empty:
            st.warning(
                "当前筛选条件下没有可推荐歌曲。请减少标签限制、降低最低流行度，"
                "或允许显式内容后重试。"
            )
        else:
            active_favorites = [
                track_id
                for track_id in context["favorite_ids"]
                if track_id != context["seed_track_id"]
            ]
            result_metrics = st.columns(4)
            result_metrics[0].metric("推荐歌曲", len(recommendations))
            result_metrics[1].metric(
                "平均匹配度", f"{recommendations['匹配度'].mean():.1f}%"
            )
            result_metrics[2].metric(
                "平均流行度", f"{recommendations['popularity'].mean():.1f}"
            )
            result_metrics[3].metric(
                "收藏画像",
                "已参与" if active_favorites else "未参与",
                help=f"有效临时喜爱歌曲：{len(active_favorites)} 首",
            )

            display = _track_display(recommendations)
            score_columns = {
                column: st.column_config.ProgressColumn(
                    min_value=0,
                    max_value=100,
                    format="%.1f",
                )
                for column in (
                    "匹配度",
                    "音频相似度",
                    "流派相似度",
                    "喜爱相似度",
                )
                if column in display.columns
            }
            st.dataframe(
                display,
                width="stretch",
                hide_index=True,
                column_config=score_columns,
            )
            if len(recommendations) < int(context["top_n"]):
                st.caption(
                    f"请求 {context['top_n']} 首，筛选和去重后共有 "
                    f"{len(recommendations)} 首有效推荐。"
                )

            selected_filter_text = (
                "、".join(context["genres"]) if context["genres"] else "不限标签"
            )
            st.caption(
                f"本次条件：{selected_filter_text}；最低流行度 {context['min_popularity']}；"
                f"{'排除' if context['exclude_explicit'] else '允许'}显式内容。"
            )

    with st.expander("推荐分数如何计算？"):
        st.markdown(
            "默认综合音频相似度、种子标签 Jaccard 相似度和临时喜爱画像相似度。"
            "当前权重为音频 **0.55**、标签 **0.15**、喜爱画像 **0.30**；"
            "没有有效喜爱歌曲时会移除喜爱权重并自动归一化其余权重。"
        )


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
        - 当前阶段：数据预处理、标签探索、智能推荐、四项分析、五张图表与数据分析页面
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
