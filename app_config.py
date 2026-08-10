"""Streamlit 应用的固定配置与菜单定义。"""

from pathlib import Path


APP_TITLE = "Spotify 流派画像与歌曲推荐系统"
DATASET_PATH = Path(__file__).resolve().with_name("dataset.csv")

MENU_HOME = "首页"
MENU_TRACK_SEARCH = "歌曲搜索"
MENU_GENRE_EXPLORER = "标签探索"
MENU_RECOMMENDATION = "智能推荐"
MENU_ANALYTICS = "数据分析"
MENU_ABOUT = "项目说明"

MENU_ITEMS = (
    MENU_HOME,
    MENU_TRACK_SEARCH,
    MENU_GENRE_EXPLORER,
    MENU_RECOMMENDATION,
    MENU_ANALYTICS,
    MENU_ABOUT,
)
