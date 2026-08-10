"""Streamlit 页面展示模块。"""

from views.about import render_about
from views.analytics import render_analytics
from views.genre_explorer import render_genre_explorer
from views.home import render_home
from views.recommendation import render_recommendation
from views.track_search import render_track_search


__all__ = [
    "render_about",
    "render_analytics",
    "render_genre_explorer",
    "render_home",
    "render_recommendation",
    "render_track_search",
]
