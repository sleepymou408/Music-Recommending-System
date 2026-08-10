"""智能推荐页。"""

from typing import Any

import pandas as pd
import streamlit as st

import music_recommender as recommender
from app_cache import (
    all_genres,
    prepare_recommendation_index,
    search_catalog,
)
from app_helpers import (
    format_genres,
    track_display,
    track_option_labels,
    tracks_for_ids,
)


SEARCH_RESULTS_KEY = "recommendation_search_results"
SEED_TRACK_ID_KEY = "recommendation_seed_track_id"
FAVORITE_IDS_KEY = "recommendation_favorite_ids"
RESULTS_KEY = "recommendation_results"
CONTEXT_KEY = "recommendation_context"
FEEDBACK_KEY = "recommendation_feedback"

SESSION_DEFAULTS = {
    SEARCH_RESULTS_KEY: None,
    SEED_TRACK_ID_KEY: None,
    FAVORITE_IDS_KEY: [],
    RESULTS_KEY: None,
    CONTEXT_KEY: None,
    FEEDBACK_KEY: None,
}


def _initialize_state() -> None:
    """初始化推荐页使用的会话状态。"""
    for key, default in SESSION_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = default.copy() if isinstance(default, list) else default


def _invalidate_recommendation() -> None:
    """种子或喜爱列表变化后，使旧推荐结果失效。"""
    st.session_state[RESULTS_KEY] = None
    st.session_state[CONTEXT_KEY] = None


def _store_search_results(data: pd.DataFrame, query: str) -> None:
    """执行搜索，并把结果与中文反馈写入会话状态。"""
    if not query.strip():
        st.session_state[SEARCH_RESULTS_KEY] = search_catalog(data, "")
        st.session_state[FEEDBACK_KEY] = (
            "warning",
            "请输入歌曲 ID、歌名或歌手名后再搜索。",
        )
        return

    try:
        search_results = search_catalog(data, query, top_n=10)
    except (TypeError, ValueError) as exc:
        st.session_state[SEARCH_RESULTS_KEY] = None
        st.session_state[FEEDBACK_KEY] = (
            "error",
            f"搜索失败：{exc}",
        )
        return

    st.session_state[SEARCH_RESULTS_KEY] = search_results
    if search_results.empty:
        st.session_state[FEEDBACK_KEY] = (
            "warning",
            f"没有找到与“{query.strip()}”匹配的歌曲，请尝试更短的关键词或歌曲 ID。",
        )
    else:
        st.session_state[FEEDBACK_KEY] = (
            "success",
            f"找到 {len(search_results)} 条结果，请确认歌手和专辑后选择歌曲。",
        )


def _render_search_results(search_results: pd.DataFrame) -> None:
    """展示搜索结果，并处理设置种子和加入喜爱操作。"""
    st.dataframe(
        track_display(search_results),
        width="stretch",
        hide_index=True,
    )
    option_labels = track_option_labels(search_results)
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
        st.session_state[SEED_TRACK_ID_KEY] = selected_search_id
        _invalidate_recommendation()
        st.success(f"已将 {option_labels[selected_search_id]} 设为种子歌曲。")

    if favorite_button_column.button(
        "加入临时喜爱",
        width="stretch",
        key="add_recommendation_favorite",
    ):
        favorite_ids = list(st.session_state[FAVORITE_IDS_KEY])
        if selected_search_id in favorite_ids:
            st.info("这首歌已经在临时喜爱列表中。")
        else:
            favorite_ids.append(selected_search_id)
            st.session_state[FAVORITE_IDS_KEY] = favorite_ids
            _invalidate_recommendation()
            st.success(f"已将 {option_labels[selected_search_id]} 加入临时喜爱。")


def _render_search(data: pd.DataFrame) -> None:
    """渲染歌曲搜索表单和结果操作区。"""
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
        _store_search_results(data, query)

    feedback = st.session_state[FEEDBACK_KEY]
    if feedback is not None:
        feedback_type, feedback_text = feedback
        getattr(st, feedback_type)(feedback_text)

    search_results = st.session_state[SEARCH_RESULTS_KEY]
    if isinstance(search_results, pd.DataFrame) and not search_results.empty:
        _render_search_results(search_results)


def _resolve_seed(data: pd.DataFrame) -> tuple[str | None, pd.DataFrame]:
    """取得当前有效种子歌曲；失效的 ID 会从会话中移除。"""
    seed_track_id = st.session_state[SEED_TRACK_ID_KEY]
    seed_rows = tracks_for_ids(
        data,
        [seed_track_id] if seed_track_id else [],
    )
    if seed_track_id and seed_rows.empty:
        st.session_state[SEED_TRACK_ID_KEY] = None
        seed_track_id = None
    return seed_track_id, seed_rows


def _resolve_favorites(data: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    """清理已经不在曲库中的临时喜爱 ID。"""
    favorite_ids = [
        str(track_id) for track_id in st.session_state[FAVORITE_IDS_KEY]
    ]
    favorite_rows = tracks_for_ids(data, favorite_ids)
    valid_favorite_ids = favorite_rows["track_id"].astype(str).tolist()
    if valid_favorite_ids != favorite_ids:
        st.session_state[FAVORITE_IDS_KEY] = valid_favorite_ids
        favorite_ids = valid_favorite_ids
    return favorite_ids, favorite_rows


def _render_favorites(
    data: pd.DataFrame,
    favorite_ids: list[str],
    favorite_rows: pd.DataFrame,
) -> tuple[list[str], pd.DataFrame]:
    """展示临时喜爱列表，并处理移除操作。"""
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
            return favorite_ids, favorite_rows

        favorite_labels = track_option_labels(favorite_rows)
        remove_ids = st.multiselect(
            "选择要移除的歌曲",
            favorite_ids,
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
                track_id for track_id in favorite_ids if track_id not in removed
            ]
            st.session_state[FAVORITE_IDS_KEY] = favorite_ids
            _invalidate_recommendation()
            favorite_rows = tracks_for_ids(data, favorite_ids)
            st.success(f"已移除 {len(removed)} 首临时喜爱歌曲。")

        if not favorite_rows.empty:
            st.dataframe(
                track_display(favorite_rows),
                width="stretch",
                hide_index=True,
            )
    return favorite_ids, favorite_rows


def _render_seed_and_favorites(
    data: pd.DataFrame,
) -> tuple[str | None, list[str]]:
    """展示种子歌曲和临时喜爱，并返回当前有效 ID。"""
    seed_track_id, seed_rows = _resolve_seed(data)

    st.subheader("2. 种子歌曲与临时喜爱")
    if seed_track_id is None:
        st.info("请先搜索歌曲，并点击“设为种子歌曲”。")
    else:
        seed = seed_rows.iloc[0]
        st.success(
            f"当前种子歌曲：**{seed['track_name']}** — {seed['artists']}，"
            f"专辑《{seed['album_name']}》，标签：{format_genres(seed['track_genre'])}。"
        )

    favorite_ids, favorite_rows = _resolve_favorites(data)
    favorite_ids, _ = _render_favorites(data, favorite_ids, favorite_rows)
    return seed_track_id, favorite_ids


def _generate_recommendations(
    data: pd.DataFrame,
    seed_track_id: str,
    favorite_ids: list[str],
    *,
    top_n: int,
    selected_genres: list[str],
    exclude_explicit: bool,
    min_popularity: int,
) -> None:
    """调用推荐服务，并保存结果及生成时的筛选上下文。"""
    favorite_rows = tracks_for_ids(data, favorite_ids)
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
        _invalidate_recommendation()
        st.error("无法生成推荐结果")
        st.warning(str(exc))
        return

    st.session_state[RESULTS_KEY] = recommendations
    st.session_state[CONTEXT_KEY] = {
        "seed_track_id": seed_track_id,
        "top_n": top_n,
        "genres": tuple(selected_genres),
        "exclude_explicit": exclude_explicit,
        "min_popularity": min_popularity,
        "favorite_ids": tuple(favorite_ids),
    }


def _render_generator(
    data: pd.DataFrame,
    seed_track_id: str | None,
    favorite_ids: list[str],
) -> None:
    """展示筛选表单并在提交时生成推荐。"""
    st.subheader("3. 设置筛选并生成推荐")
    if seed_track_id is None:
        st.warning("选择种子歌曲后，推荐筛选选项会显示在这里。")
        return

    with st.form("recommendation_filter_form"):
        filter_column, option_column = st.columns(2)
        with filter_column:
            selected_genres = st.multiselect(
                "限定标签（可不选）",
                all_genres(data),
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
        _generate_recommendations(
            data,
            seed_track_id,
            favorite_ids,
            top_n=top_n,
            selected_genres=selected_genres,
            exclude_explicit=exclude_explicit,
            min_popularity=min_popularity,
        )


def _render_result_metrics(
    recommendations: pd.DataFrame,
    context: dict[str, Any],
) -> None:
    """展示推荐数量、平均分和画像参与状态。"""
    active_favorites = [
        track_id
        for track_id in context["favorite_ids"]
        if track_id != context["seed_track_id"]
    ]
    result_metrics = st.columns(4)
    result_metrics[0].metric("推荐歌曲", len(recommendations))
    result_metrics[1].metric(
        "平均匹配度",
        f"{recommendations['匹配度'].mean():.1f}%",
    )
    result_metrics[2].metric(
        "平均流行度",
        f"{recommendations['popularity'].mean():.1f}",
    )
    result_metrics[3].metric(
        "收藏画像",
        "已参与" if active_favorites else "未参与",
        help=f"有效临时喜爱歌曲：{len(active_favorites)} 首",
    )


def _render_results() -> None:
    """展示当前会话中的推荐结果。"""
    recommendations = st.session_state[RESULTS_KEY]
    context = st.session_state[CONTEXT_KEY]
    if not isinstance(recommendations, pd.DataFrame):
        return

    st.subheader("4. 推荐结果")
    if recommendations.empty:
        st.warning(
            "当前筛选条件下没有可推荐歌曲。请减少标签限制、降低最低流行度，"
            "或允许显式内容后重试。"
        )
        return

    _render_result_metrics(recommendations, context)
    display = track_display(recommendations)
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


def _render_score_explanation() -> None:
    """展示推荐分数的简要说明。"""
    with st.expander("推荐分数如何计算？"):
        st.markdown(
            "默认综合音频相似度、种子标签 Jaccard 相似度和临时喜爱画像相似度。"
            "当前权重为音频 **0.55**、标签 **0.15**、喜爱画像 **0.30**；"
            "没有有效喜爱歌曲时会移除喜爱权重并自动归一化其余权重。"
        )


def render_recommendation(data: pd.DataFrame) -> None:
    """渲染搜索、种子、喜爱、筛选和推荐结果完整流程。"""
    st.title("✨ 智能推荐")
    st.write(
        "搜索并选择一首种子歌曲，再通过音频特征、标签和临时喜爱歌曲发现相似音乐。"
    )
    st.caption(
        "推荐结果来自当前静态数据集；同歌手同歌名的跨专辑版本只保留流行度最高的一首，"
        "不包含实时播放数据。"
    )

    _initialize_state()
    _render_search(data)
    seed_track_id, favorite_ids = _render_seed_and_favorites(data)
    _render_generator(data, seed_track_id, favorite_ids)
    _render_results()
    _render_score_explanation()
