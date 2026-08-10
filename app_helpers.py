"""可被多个 Streamlit 页面复用的纯展示辅助函数。"""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


def show_figure(figure) -> None:
    """在 Streamlit 中显示 Figure，并及时释放 Matplotlib 资源。"""
    try:
        st.pyplot(figure, width="stretch", clear_figure=False)
    finally:
        plt.close(figure)


def format_genres(value: object) -> str:
    """将单标签或多标签值转换为适合表格展示的文本。"""
    if isinstance(value, (tuple, list, set, frozenset)):
        return "、".join(str(genre) for genre in value)
    if value is None or value is pd.NA:
        return ""
    return str(value)


def tracks_for_ids(
    data: pd.DataFrame,
    track_ids: list[str],
) -> pd.DataFrame:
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


def track_option_labels(tracks: pd.DataFrame) -> dict[str, str]:
    """生成包含歌名、歌手与专辑的选择器标签。"""
    return {
        str(row.track_id): (
            f"{row.track_name} — {row.artists}《{row.album_name}》"
        )
        for row in tracks.itertuples(index=False)
    }


def track_display(frame: pd.DataFrame) -> pd.DataFrame:
    """将搜索或推荐结果转换为统一中文展示表。"""
    display = frame.copy()
    if "track_genre" in display.columns:
        display["track_genre"] = display["track_genre"].map(format_genres)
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
