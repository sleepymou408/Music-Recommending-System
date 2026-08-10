"""项目说明页。"""

import pandas as pd
import streamlit as st


def render_about(_: pd.DataFrame) -> None:
    """展示项目用途、数据文件和启动方式。"""
    st.title("ℹ️ 项目说明")
    st.write(
        "本项目使用 Spotify Tracks Dataset，采用基于音频特征的内容推荐方法，"
        "仅用于课程学习与数据分析演示。"
    )
    st.markdown(
        """
        - 数据文件：`dataset.csv`
        - 启动命令：`streamlit run app.py`
        - 当前阶段：数据预处理、标签探索、智能推荐、四项分析、五张图表与数据分析页面
        """
    )
