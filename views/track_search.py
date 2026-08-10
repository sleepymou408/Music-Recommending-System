"""独立歌曲搜索与歌曲简介页。"""

import pandas as pd
import streamlit as st

from app_cache import search_catalog
from app_helpers import format_genres, tracks_for_ids


SEARCH_RESULTS_KEY = "track_search_results"
SEARCH_FEEDBACK_KEY = "track_search_feedback"
DETAIL_TRACK_ID_KEY = "track_search_detail_id"

KEY_NAMES = {
    0: "C",
    1: "C♯/D♭",
    2: "D",
    3: "D♯/E♭",
    4: "E",
    5: "F",
    6: "F♯/G♭",
    7: "G",
    8: "G♯/A♭",
    9: "A",
    10: "A♯/B♭",
    11: "B",
}

AUDIO_FEATURES = (
    ("danceability", "舞蹈性", "适合随音乐舞动的程度"),
    ("energy", "能量", "音乐听感的活跃与强烈程度"),
    ("valence", "愉悦度", "音乐表达的积极、愉悦程度"),
    ("acousticness", "原声性", "歌曲使用原声乐器的可能程度"),
    ("instrumentalness", "器乐性", "歌曲不含人声的可能程度"),
    ("liveness", "现场感", "录音中出现现场观众的可能程度"),
    ("speechiness", "语言性", "歌曲中口语内容所占的程度"),
)


def _numeric_value(track: pd.Series, column: str) -> float | None:
    """读取一个有限数值；缺失或无法转换时返回 None。"""
    value = pd.to_numeric(pd.Series([track.get(column)]), errors="coerce").iloc[0]
    if pd.isna(value):
        return None
    return float(value)


def format_duration(track: pd.Series) -> str:
    """将歌曲时长格式化为“分:秒”."""
    duration_ms = _numeric_value(track, "duration_ms")
    if duration_ms is None:
        duration_min = _numeric_value(track, "duration_min")
        duration_ms = None if duration_min is None else duration_min * 60_000
    if duration_ms is None or duration_ms < 0:
        return "暂无数据"

    total_seconds = int(round(duration_ms / 1000))
    minutes, seconds = divmod(total_seconds, 60)
    return f"{minutes}:{seconds:02d}"


def format_key_and_mode(track: pd.Series) -> str:
    """将 Spotify 调号编号和大小调转换为可读文本。"""
    key_value = _numeric_value(track, "key")
    key_name = KEY_NAMES.get(int(key_value), "未知") if key_value is not None else "未知"

    mode_name = track.get("mode_name")
    if pd.isna(mode_name) or not str(mode_name).strip():
        mode_value = _numeric_value(track, "mode")
        mode_name = {0: "小调", 1: "大调"}.get(
            int(mode_value) if mode_value is not None else -1,
            "调式未知",
        )
    return f"{key_name} {mode_name}"


def build_track_summary(track: pd.Series) -> str:
    """根据歌曲元数据和主要音频特征生成简短、可解释的简介。"""
    name = str(track.get("track_name", "未知歌曲"))
    artist = str(track.get("artists", "未知歌手"))
    album = str(track.get("album_name", "未知专辑"))
    genres = format_genres(track.get("track_genre")) or "暂无标签"

    feature_parts = []
    for label, column in (
        ("能量", "energy"),
        ("舞蹈性", "danceability"),
        ("愉悦度", "valence"),
    ):
        value = _numeric_value(track, column)
        if value is None:
            continue
        level = "较高" if value >= 0.67 else "适中" if value >= 0.34 else "较低"
        feature_parts.append(f"{label}{level}")

    feature_text = "，".join(feature_parts)
    if feature_text:
        feature_text = f"；从数据特征看，这首歌的{feature_text}"
    return (
        f"“{name}”由 {artist} 演唱，收录于《{album}》。"
        f"数据集标签为 {genres}{feature_text}。"
    )


def build_audio_feature_display(track: pd.Series) -> pd.DataFrame:
    """生成适合详情页展示的 0–100 音频特征表。"""
    rows = []
    for column, label, description in AUDIO_FEATURES:
        value = _numeric_value(track, column)
        if value is None:
            continue
        rows.append(
            {
                "音频特征": label,
                "特征值": round(value * 100, 1),
                "含义": description,
            }
        )
    return pd.DataFrame(rows, columns=["音频特征", "特征值", "含义"])


def _initialize_state() -> None:
    """初始化独立搜索页的会话状态。"""
    st.session_state.setdefault(SEARCH_RESULTS_KEY, None)
    st.session_state.setdefault(SEARCH_FEEDBACK_KEY, None)
    st.session_state.setdefault(DETAIL_TRACK_ID_KEY, None)


def _search(data: pd.DataFrame, query: str) -> None:
    """执行搜索，并保存结果和中文反馈。"""
    normalized_query = query.strip()
    if not normalized_query:
        st.session_state[SEARCH_RESULTS_KEY] = search_catalog(data, "")
        st.session_state[SEARCH_FEEDBACK_KEY] = (
            "warning",
            "请输入歌曲 ID、歌名或歌手名后再搜索。",
        )
        return

    try:
        results = search_catalog(data, normalized_query, top_n=10)
    except (TypeError, ValueError) as exc:
        st.session_state[SEARCH_RESULTS_KEY] = None
        st.session_state[SEARCH_FEEDBACK_KEY] = ("error", f"搜索失败：{exc}")
        return

    st.session_state[SEARCH_RESULTS_KEY] = results
    if results.empty:
        st.session_state[SEARCH_FEEDBACK_KEY] = (
            "warning",
            f"没有找到与“{normalized_query}”匹配的歌曲，请尝试更短的关键词或歌曲 ID。",
        )
    else:
        st.session_state[SEARCH_FEEDBACK_KEY] = (
            "success",
            f"找到 {len(results)} 条结果。点击歌曲右侧的按钮可查看完整简介。",
        )


def _render_search_results(results: pd.DataFrame) -> None:
    """以可直接点击的列表展示搜索结果。"""
    st.subheader("搜索结果")
    for position, row in enumerate(results.itertuples(index=False)):
        with st.container(border=True):
            description_column, action_column = st.columns([5, 1])
            description_column.markdown(f"**{row.track_name}**")
            description_column.write(f"{row.artists} · 《{row.album_name}》")
            description_column.caption(
                f"标签：{format_genres(row.track_genre) or '暂无'}　·　"
                f"流行度：{row.popularity if not pd.isna(row.popularity) else '暂无'}　·　"
                f"匹配方式：{row.匹配方式}"
            )
            if action_column.button(
                "查看简介",
                key=f"open_track_detail_{position}_{row.track_id}",
                width="stretch",
            ):
                st.session_state[DETAIL_TRACK_ID_KEY] = str(row.track_id)
                st.rerun()


def _render_search_page(data: pd.DataFrame) -> None:
    """展示搜索表单、反馈和可点击结果。"""
    st.title("🔎 歌曲搜索")
    st.write("按歌曲 ID、歌名或歌手名检索曲库，并打开歌曲简介查看详细资料。")
    st.caption(
        "搜索基于当前静态 Spotify Tracks Dataset；"
        "同歌名、同歌手的跨专辑版本优先展示流行度最高的一首。"
    )

    with st.form("standalone_track_search_form"):
        query = st.text_input(
            "输入歌曲 ID、歌名或歌手名",
            placeholder="例如：I Ain't Worried、Taylor Swift 或 Spotify track_id",
            key="standalone_track_search_query",
        )
        submitted = st.form_submit_button(
            "搜索歌曲",
            type="primary",
            width="stretch",
        )

    if submitted:
        _search(data, query)

    feedback = st.session_state[SEARCH_FEEDBACK_KEY]
    if feedback is not None:
        feedback_type, feedback_text = feedback
        getattr(st, feedback_type)(feedback_text)

    results = st.session_state[SEARCH_RESULTS_KEY]
    if isinstance(results, pd.DataFrame) and not results.empty:
        _render_search_results(results)


def _render_track_detail(data: pd.DataFrame, track_id: str) -> None:
    """展示指定歌曲的简介、基本资料和音频特征。"""
    if st.button("← 返回搜索结果", key="back_to_track_search"):
        st.session_state[DETAIL_TRACK_ID_KEY] = None
        st.rerun()

    tracks = tracks_for_ids(data, [track_id])
    if tracks.empty:
        st.session_state[DETAIL_TRACK_ID_KEY] = None
        st.warning("这首歌已经不在当前曲库中，请返回后重新搜索。")
        return

    track = tracks.iloc[0]
    st.caption("歌曲简介")
    st.title(str(track["track_name"]))
    st.markdown(f"### {track['artists']} · 《{track['album_name']}》")
    st.info(build_track_summary(track))

    popularity = _numeric_value(track, "popularity")
    tempo = _numeric_value(track, "tempo")
    metric_columns = st.columns(5)
    metric_columns[0].metric(
        "流行度",
        "暂无" if popularity is None else f"{popularity:.0f}/100",
    )
    metric_columns[1].metric("时长", format_duration(track))
    metric_columns[2].metric(
        "节奏",
        "暂无" if tempo is None else f"{tempo:.1f} BPM",
    )
    metric_columns[3].metric("调性", format_key_and_mode(track))
    explicit = track.get("explicit", False)
    metric_columns[4].metric(
        "显式内容",
        "是" if not pd.isna(explicit) and bool(explicit) else "否",
    )

    st.subheader("歌曲资料")
    details = pd.DataFrame(
        {
            "项目": ["歌曲 ID", "歌手", "专辑", "流派与场景标签"],
            "内容": [
                str(track["track_id"]),
                str(track["artists"]),
                str(track["album_name"]),
                format_genres(track.get("track_genre")) or "暂无",
            ],
        }
    )
    st.dataframe(details, width="stretch", hide_index=True)

    st.subheader("主要音频特征")
    st.caption("特征值由原始 0–1 数值换算为 0–100，仅表示该字段的大小，不是排名。")
    features = build_audio_feature_display(track)
    if features.empty:
        st.info("这首歌没有可用于展示的音频特征。")
    else:
        st.dataframe(
            features,
            width="stretch",
            hide_index=True,
            column_config={
                "特征值": st.column_config.ProgressColumn(
                    min_value=0,
                    max_value=100,
                    format="%.1f",
                )
            },
        )
    st.caption(
        "所有资料均来自当前静态数据集；项目不包含专辑封面、试听地址或完整音频。"
    )


def render_track_search(data: pd.DataFrame) -> None:
    """渲染独立搜索页，并在搜索列表和歌曲详情之间切换。"""
    _initialize_state()
    detail_track_id = st.session_state[DETAIL_TRACK_ID_KEY]
    if detail_track_id:
        _render_track_detail(data, str(detail_track_id))
    else:
        _render_search_page(data)
