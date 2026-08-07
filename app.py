"""Spotify 流派画像与歌曲推荐系统的 Streamlit 应用入口。"""

from pathlib import Path

import pandas as pd
import streamlit as st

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
        "当前版本已完成应用入口、统一数据加载和五个功能区骨架。"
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


def render_analytics(_: pd.DataFrame) -> None:
    st.title("📊 数据分析")
    st.write("查看标签流行度、音频特征差异及特征相关性分析。")
    st.info("四项统计分析和至少五张交互图表将在分析阶段接入。")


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
        - 当前阶段：应用骨架、缓存数据加载与五个菜单入口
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
