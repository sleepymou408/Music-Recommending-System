"""Spotify 流派画像与歌曲推荐系统的 Streamlit 应用入口。"""

import pandas as pd
import streamlit as st

from app_cache import load_app_data
from app_config import APP_TITLE, DATASET_PATH, MENU_ITEMS
from views import (
    render_about,
    render_analytics,
    render_genre_explorer,
    render_home,
    render_recommendation,
    render_track_search,
)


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
    """渲染六个固定菜单入口并返回当前选择。"""
    with st.sidebar:
        st.markdown("## 音乐推荐系统 by sleepymou")
        st.caption("探索 114 个流派与场景标签")
        page = st.radio(
            "功能菜单",
            MENU_ITEMS,
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("基于 Spotify Tracks Dataset 的课程项目")
    return page


PAGE_RENDERERS = {
    MENU_ITEMS[0]: render_home,
    MENU_ITEMS[1]: render_track_search,
    MENU_ITEMS[2]: render_genre_explorer,
    MENU_ITEMS[3]: render_recommendation,
    MENU_ITEMS[4]: render_analytics,
    MENU_ITEMS[5]: render_about,
}


def main() -> None:
    """配置应用、加载数据并分发当前页面。"""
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
