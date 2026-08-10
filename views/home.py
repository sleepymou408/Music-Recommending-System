"""首页。"""

import pandas as pd
import streamlit as st

from app_cache import all_genres
from app_config import APP_TITLE


def render_home(data: pd.DataFrame) -> None:
    """展示项目概览和数据规模。"""
    st.markdown('<p class="app-kicker">Welcome</p>', unsafe_allow_html=True)
    st.title(APP_TITLE)
    st.markdown(
        '<p class="app-subtitle">浏览音乐标签画像，并通过歌曲特征发现相似音乐。</p>',
        unsafe_allow_html=True,
    )

    genre_names = all_genres(data)
    popularity = data["popularity"].dropna()
    popularity_range = (
        f"{int(popularity.min())}–{int(popularity.max())}"
        if not popularity.empty
        else "暂无数据"
    )

    column1, column2, column3 = st.columns(3)
    column1.metric("唯一歌曲", f"{len(data):,}")
    column2.metric("流派与场景标签", f"{len(genre_names):,}")
    column3.metric("流行度范围", popularity_range)

    st.subheader("开始探索")
    st.write(
        "请从左侧菜单进入标签探索、智能推荐或数据分析页面。"
        "当前版本已完成统一数据加载、标签探索、智能推荐、数据分析和五个菜单入口。"
    )
