"""业务服务与 Streamlit 缓存之间的适配层。"""

from pathlib import Path

import pandas as pd
import streamlit as st

import analysis_service as analysis
import data_preprocessor as data_preprocessor
import genre_service as genres
import music_recommender as recommender
import search_service


@st.cache_data(show_spinner=False)
def load_app_data(file_path: str) -> pd.DataFrame:
    """读取并预处理数据；相同文件在应用运行期间只处理一次。"""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"未找到数据文件：{path.name}。"
            "请将 dataset.csv 放在 app.py 所在的项目根目录。"
        )

    data = data_preprocessor.preprocess_data(path)
    if data.empty:
        raise ValueError("数据预处理后没有可用歌曲，请检查 dataset.csv 的内容。")
    return data


@st.cache_data(show_spinner=False)
def all_genres(data: pd.DataFrame) -> list[str]:
    """从一行一首歌曲的数据中取得排序后的全部标签。"""
    return genres.list_genres(data)


@st.cache_data(show_spinner=False)
def prepare_genre_detail(
    data: pd.DataFrame,
    genre: str,
) -> dict[str, object]:
    """缓存单个标签的统计画像与代表歌曲。"""
    return genres.build_genre_detail(data, genre)


@st.cache_resource(show_spinner=False)
def prepare_recommendation_index(
    data: pd.DataFrame,
) -> recommender.RecommendationIndex:
    """缓存全曲库标准化索引，供多次推荐复用。"""
    return recommender.build_recommendation_index(data)


@st.cache_data(show_spinner=False)
def search_catalog(
    data: pd.DataFrame,
    query: str,
    top_n: int = 10,
) -> pd.DataFrame:
    """缓存歌曲搜索结果，避免重复扫描整个曲库。"""
    return search_service.search(data, query, top_n=top_n)


@st.cache_data(show_spinner=False)
def prepare_analysis_results(
    data: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """缓存四项分析的结构化结果。"""
    return {
        "genre_popularity": analysis.analyze_genre_popularity(data),
        "genre_profiles": analysis.analyze_genre_feature_profiles(data),
        "popularity_factors": analysis.analyze_popularity_factors(data),
        "explicit_popularity": analysis.analyze_explicit_popularity(data),
    }
