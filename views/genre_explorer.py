"""标签探索页。"""

import pandas as pd
import streamlit as st

import analysis_service as analysis
from app_cache import all_genres, prepare_genre_detail
from app_helpers import show_figure


def _render_metrics(metrics: pd.Series, genre_count: int) -> None:
    """展示标签的五个核心指标。"""
    metric_columns = st.columns(5)
    metric_columns[0].metric("歌曲数量", f"{int(metrics['歌曲数量']):,}")
    metric_columns[1].metric("平均流行度", f"{metrics['平均流行度']:.1f}")
    metric_columns[2].metric(
        "流行度排名",
        f"{int(metrics['流行度排名'])}/{genre_count}",
    )
    metric_columns[3].metric("平均节奏", f"{metrics['平均BPM']:.1f} BPM")
    metric_columns[4].metric(
        "显式内容比例",
        f"{metrics['显式内容比例']:.1%}",
    )


def _render_profile(detail: dict[str, object]) -> None:
    """展示标签雷达图、原始特征均值和补充指标。"""
    metrics = detail["metrics"]
    radar_column, feature_column = st.columns([1.15, 0.85])
    with radar_column:
        st.subheader("标签音频画像")
        show_figure(
            analysis.plot_genre_radar(
                detail["radar_profile"],
                str(detail["genre"]),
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


def _render_popular_tracks(tracks: pd.DataFrame) -> None:
    """展示标签内最热门歌曲。"""
    display = tracks.rename(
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
        display.loc[:, ["歌名", "歌手", "专辑", "流行度", "歌曲 ID"]],
        width="stretch",
        hide_index=True,
    )
    if len(display) < 10:
        st.caption(f"该标签仅有 {len(display)} 首可用歌曲，因此全部列出。")


def _render_typical_tracks(tracks: pd.DataFrame) -> None:
    """展示最接近标签音频特征中心的歌曲。"""
    display = tracks.rename(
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
        display.loc[
            :,
            ["歌名", "歌手", "专辑", "流行度", "典型度", "歌曲 ID"],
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
    if len(display) < 10:
        st.caption(f"该标签仅有 {len(display)} 首可用歌曲，因此全部列出。")


def render_genre_explorer(data: pd.DataFrame) -> None:
    """渲染标签画像、音频特征和代表歌曲。"""
    st.title("🎸 标签探索")
    st.write("选择音乐流派、情绪或使用场景标签，查看它的数据画像和代表歌曲。")
    st.caption(
        "统计基于预处理后的一行一首唯一歌曲数据；多标签歌曲会分别计入其所属标签。"
    )

    genre_names = all_genres(data)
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

    _render_metrics(detail["metrics"], len(genre_names))
    st.info(str(detail["description"]))
    _render_profile(detail)

    popular_tab, typical_tab = st.tabs(["🔥 最热门歌曲", "🎯 最典型歌曲"])
    with popular_tab:
        _render_popular_tracks(detail["popular_tracks"])
    with typical_tab:
        _render_typical_tracks(detail["typical_tracks"])
