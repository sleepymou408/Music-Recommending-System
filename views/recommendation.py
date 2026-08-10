"""智能推荐页。"""

import math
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
from recommender_utils import RECOMMENDATION_FACTORS


CATALOG_SEED_MODE = "曲库歌曲"
CUSTOM_SEED_MODE = "自定义歌曲特征"
SEED_MODE_KEY = "recommendation_seed_mode"
SEARCH_RESULTS_KEY = "recommendation_search_results"
SEED_TRACK_ID_KEY = "recommendation_seed_track_id"
CUSTOM_SEED_KEY = "recommendation_custom_seed"
FAVORITE_IDS_KEY = "recommendation_favorite_ids"
RESULTS_KEY = "recommendation_results"
CONTEXT_KEY = "recommendation_context"
FEEDBACK_KEY = "recommendation_feedback"

SESSION_DEFAULTS = {
    SEED_MODE_KEY: CATALOG_SEED_MODE,
    SEARCH_RESULTS_KEY: None,
    SEED_TRACK_ID_KEY: None,
    CUSTOM_SEED_KEY: None,
    FAVORITE_IDS_KEY: [],
    RESULTS_KEY: None,
    CONTEXT_KEY: None,
    FEEDBACK_KEY: None,
}

CUSTOM_FEATURE_LABELS = {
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

CUSTOM_FEATURE_RANGES = {
    "danceability": (0.0, 1.0),
    "energy": (0.0, 1.0),
    "loudness": (-60.0, 5.0),
    "speechiness": (0.0, 1.0),
    "acousticness": (0.0, 1.0),
    "instrumentalness": (0.0, 1.0),
    "liveness": (0.0, 1.0),
    "valence": (0.0, 1.0),
    "tempo": (0.0, 250.0),
    "duration_min": (0.5, 15.0),
}


def build_custom_seed(
    feature_values: dict[str, float],
    genres: list[str] | tuple[str, ...],
) -> pd.Series:
    """构造不依赖曲库 track_id 的虚拟种子歌曲。"""
    missing = [
        feature
        for feature in RECOMMENDATION_FACTORS
        if feature not in feature_values
    ]
    if missing:
        raise ValueError(f"自定义种子缺少推荐特征：{missing}")

    normalized_values = {}
    for feature in RECOMMENDATION_FACTORS:
        value = feature_values[feature]
        if isinstance(value, bool):
            raise TypeError(f"{CUSTOM_FEATURE_LABELS[feature]}必须是数值")
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"{CUSTOM_FEATURE_LABELS[feature]}必须是数值"
            ) from exc
        if not math.isfinite(numeric_value):
            raise ValueError(
                f"{CUSTOM_FEATURE_LABELS[feature]}必须是有限数值"
            )
        minimum, maximum = CUSTOM_FEATURE_RANGES[feature]
        if not minimum <= numeric_value <= maximum:
            raise ValueError(
                f"{CUSTOM_FEATURE_LABELS[feature]}必须在 "
                f"{minimum:g} 到 {maximum:g} 之间"
            )
        normalized_values[feature] = numeric_value

    normalized_genres = tuple(
        dict.fromkeys(
            str(genre).strip()
            for genre in genres
            if str(genre).strip()
        )
    )
    return pd.Series(
        {
            "track_name": "自定义目标歌曲",
            "artists": "用户设定",
            "album_name": "虚拟种子",
            "track_genre": normalized_genres,
            **normalized_values,
        }
    )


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
    st.markdown("#### 搜索曲库歌曲")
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


def _custom_seed_default(
    custom_seed: pd.Series | None,
    feature: str,
    fallback: float,
) -> float:
    """从已保存的虚拟种子读取控件默认值。"""
    if custom_seed is None or feature not in custom_seed.index:
        return fallback
    value = pd.to_numeric(
        pd.Series([custom_seed[feature]]),
        errors="coerce",
    ).iloc[0]
    if pd.isna(value) or not math.isfinite(float(value)):
        return fallback
    return float(value)


def _render_custom_seed_builder(data: pd.DataFrame) -> None:
    """展示自定义特征表单，并保存一首虚拟种子歌曲。"""
    st.markdown("#### 构造自定义目标歌曲")
    st.write(
        "调整下列特征后，系统会把它们组合成一首虚拟种子歌。"
        "这首歌不会写入数据集，推荐结果仍然来自真实曲库。"
    )
    st.caption(
        "0–1 特征越靠右表示该属性越明显；标签可不选，"
        "不选时推荐器会自动把标签权重分配给其他有效信号。"
    )

    saved_seed = st.session_state[CUSTOM_SEED_KEY]
    custom_seed = saved_seed if isinstance(saved_seed, pd.Series) else None
    default_genres = (
        list(custom_seed.get("track_genre", ()))
        if custom_seed is not None
        else []
    )
    genre_options = all_genres(data)

    with st.form("custom_recommendation_seed_form"):
        left_column, right_column = st.columns(2)
        with left_column:
            danceability = st.slider(
                "舞蹈性",
                0.0,
                1.0,
                _custom_seed_default(custom_seed, "danceability", 0.50),
                0.05,
                help="越高越适合随节奏舞动。",
                key="custom_seed_danceability",
            )
            energy = st.slider(
                "能量",
                0.0,
                1.0,
                _custom_seed_default(custom_seed, "energy", 0.50),
                0.05,
                help="越高通常听感越活跃、强烈。",
                key="custom_seed_energy",
            )
            valence = st.slider(
                "愉悦度",
                0.0,
                1.0,
                _custom_seed_default(custom_seed, "valence", 0.50),
                0.05,
                help="越高越偏积极、明快的音乐表达。",
                key="custom_seed_valence",
            )
            acousticness = st.slider(
                "原声性",
                0.0,
                1.0,
                _custom_seed_default(custom_seed, "acousticness", 0.30),
                0.05,
                help="越高越偏向原声乐器和自然录音质感。",
                key="custom_seed_acousticness",
            )
            duration_min = st.slider(
                "时长（分钟）",
                0.5,
                15.0,
                _custom_seed_default(custom_seed, "duration_min", 3.50),
                0.10,
                key="custom_seed_duration",
            )
        with right_column:
            loudness = st.slider(
                "响度（dB）",
                -60.0,
                5.0,
                _custom_seed_default(custom_seed, "loudness", -8.0),
                0.5,
                help="越接近 0 dB 通常整体听感越响。",
                key="custom_seed_loudness",
            )
            speechiness = st.slider(
                "语言性",
                0.0,
                1.0,
                _custom_seed_default(custom_seed, "speechiness", 0.10),
                0.05,
                help="越高表示口语、说唱或讲话内容越明显。",
                key="custom_seed_speechiness",
            )
            instrumentalness = st.slider(
                "器乐性",
                0.0,
                1.0,
                _custom_seed_default(custom_seed, "instrumentalness", 0.05),
                0.05,
                help="越高表示歌曲越可能不含人声。",
                key="custom_seed_instrumentalness",
            )
            liveness = st.slider(
                "现场感",
                0.0,
                1.0,
                _custom_seed_default(custom_seed, "liveness", 0.15),
                0.05,
                help="越高表示录音越可能具有现场表演特征。",
                key="custom_seed_liveness",
            )
            tempo = st.slider(
                "节奏（BPM）",
                0.0,
                250.0,
                _custom_seed_default(custom_seed, "tempo", 120.0),
                1.0,
                key="custom_seed_tempo",
            )

        selected_genres = st.multiselect(
            "目标标签（可不选）",
            genre_options,
            default=[
                genre for genre in default_genres if genre in genre_options
            ],
            help="选择后，标签 Jaccard 相似度会参与最终匹配度。",
            key="custom_seed_genres",
        )
        submitted = st.form_submit_button(
            "应用自定义歌曲特征",
            type="primary",
            width="stretch",
        )

    if submitted:
        feature_values = {
            "danceability": danceability,
            "energy": energy,
            "loudness": loudness,
            "speechiness": speechiness,
            "acousticness": acousticness,
            "instrumentalness": instrumentalness,
            "liveness": liveness,
            "valence": valence,
            "tempo": tempo,
            "duration_min": duration_min,
        }
        try:
            st.session_state[CUSTOM_SEED_KEY] = build_custom_seed(
                feature_values,
                selected_genres,
            )
        except (TypeError, ValueError) as exc:
            st.error("无法创建自定义目标歌曲")
            st.warning(str(exc))
        else:
            _invalidate_recommendation()
            st.success("已应用自定义歌曲特征，可以继续设置筛选并生成推荐。")


def _render_seed_mode(data: pd.DataFrame) -> str:
    """选择真实歌曲或自定义特征，并展示对应输入区域。"""
    st.subheader("1. 选择推荐目标")
    seed_mode = st.radio(
        "种子歌曲来源",
        (CATALOG_SEED_MODE, CUSTOM_SEED_MODE),
        horizontal=True,
        key=SEED_MODE_KEY,
        on_change=_invalidate_recommendation,
    )
    if seed_mode == CATALOG_SEED_MODE:
        _render_search(data)
    else:
        _render_custom_seed_builder(data)
    return seed_mode


def _resolve_catalog_seed(data: pd.DataFrame) -> tuple[str | None, pd.DataFrame]:
    """取得当前有效曲库种子；失效的 ID 会从会话中移除。"""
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
    seed_mode: str,
) -> tuple[str | pd.Series | None, list[str]]:
    """展示当前推荐目标和临时喜爱，并返回有效种子。"""
    seed_track_id, seed_rows = _resolve_catalog_seed(data)
    custom_seed = st.session_state[CUSTOM_SEED_KEY]

    st.subheader("2. 推荐目标与临时喜爱")
    if seed_mode == CUSTOM_SEED_MODE:
        if not isinstance(custom_seed, pd.Series):
            seed: str | pd.Series | None = None
            st.info("请先调整特征，并点击“应用自定义歌曲特征”。")
        else:
            seed = custom_seed
            genres = format_genres(custom_seed.get("track_genre")) or "未设置"
            st.success(
                "当前推荐目标：**自定义歌曲特征**；"
                f"节奏 {custom_seed['tempo']:.0f} BPM，"
                f"时长 {custom_seed['duration_min']:.1f} 分钟，"
                f"标签：{genres}。"
            )
            st.caption(
                "该虚拟种子没有 track_id，也不会加入或修改 dataset.csv。"
            )
    elif seed_track_id is None:
        seed = None
        st.info("请先搜索歌曲，并点击“设为种子歌曲”。")
    else:
        seed_row = seed_rows.iloc[0]
        st.success(
            f"当前种子歌曲：**{seed_row['track_name']}** — {seed_row['artists']}，"
            f"专辑《{seed_row['album_name']}》，"
            f"标签：{format_genres(seed_row['track_genre'])}。"
        )
        seed = seed_track_id

    favorite_ids, favorite_rows = _resolve_favorites(data)
    favorite_ids, _ = _render_favorites(data, favorite_ids, favorite_rows)
    return seed, favorite_ids


def _generate_recommendations(
    data: pd.DataFrame,
    seed: str | pd.Series,
    favorite_ids: list[str],
    *,
    seed_mode: str,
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
                seed,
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
    seed_track_id = seed if isinstance(seed, str) else ""
    st.session_state[CONTEXT_KEY] = {
        "seed_track_id": seed_track_id,
        "seed_mode": seed_mode,
        "top_n": top_n,
        "genres": tuple(selected_genres),
        "exclude_explicit": exclude_explicit,
        "min_popularity": min_popularity,
        "favorite_ids": tuple(favorite_ids),
    }


def _render_generator(
    data: pd.DataFrame,
    seed: str | pd.Series | None,
    favorite_ids: list[str],
    seed_mode: str,
) -> None:
    """展示筛选表单并在提交时生成推荐。"""
    st.subheader("3. 设置筛选并生成推荐")
    if seed is None:
        st.warning("确定推荐目标后，推荐筛选选项会显示在这里。")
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
            seed,
            favorite_ids,
            seed_mode=seed_mode,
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
        if track_id != context.get("seed_track_id", "")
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

    if context.get("seed_mode") == CUSTOM_SEED_MODE:
        st.info(
            "本次结果使用用户构造的虚拟种子歌进行匹配；"
            "虚拟种子本身不属于数据集，也不会出现在推荐列表中。"
        )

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
    seed_text = (
        "自定义歌曲特征"
        if context.get("seed_mode") == CUSTOM_SEED_MODE
        else "曲库种子歌曲"
    )
    st.caption(
        f"本次目标：{seed_text}；条件：{selected_filter_text}；"
        f"最低流行度 {context['min_popularity']}；"
        f"{'排除' if context['exclude_explicit'] else '允许'}显式内容。"
    )


def _render_score_explanation() -> None:
    """展示推荐分数的简要说明。"""
    with st.expander("推荐分数如何计算？"):
        st.markdown(
            "默认综合音频相似度、种子标签 Jaccard 相似度和临时喜爱画像相似度。"
            "当前权重为音频 **0.55**、标签 **0.15**、喜爱画像 **0.30**；"
            "没有有效喜爱歌曲或自定义种子没有标签时，会移除对应权重并自动"
            "归一化其余权重。自定义种子只作为匹配目标，不会写入曲库。"
        )


def render_recommendation(data: pd.DataFrame) -> None:
    """渲染真实或自定义种子、喜爱、筛选和推荐结果完整流程。"""
    st.title("✨ 智能推荐")
    st.write(
        "选择一首曲库歌曲，或自行构造一首虚拟种子歌，"
        "再通过音频特征、标签和临时喜爱歌曲发现相似音乐。"
    )
    st.caption(
        "推荐结果来自当前静态数据集；同歌手同歌名的跨专辑版本只保留流行度最高的一首，"
        "不包含实时播放数据。"
    )

    _initialize_state()
    seed_mode = _render_seed_mode(data)
    seed, favorite_ids = _render_seed_and_favorites(data, seed_mode)
    _render_generator(data, seed, favorite_ids, seed_mode)
    _render_results()
    _render_score_explanation()
