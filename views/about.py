"""项目说明页。"""

import pandas as pd
import streamlit as st


DATASET_DESCRIPTION = """
项目使用 Kaggle 上的
[Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)，
`dataset.csv` 包含 114,000 条原始记录和 21 个字段。主要字段包括歌曲 ID、
歌名、歌手、专辑、流行度、时长、显式内容标记、流派与场景标签，以及舞蹈性、
能量、响度、语言性、原声性、器乐性、现场感、愉悦度和节奏等音频特征。

数据中的 `rock`、`jazz` 等音乐流派与 `happy`、`study`、`sleep` 等情绪或
使用场景采用相同的 `track_genre` 字段，因此本项目统一称它们为“流派与场景标签”。
"""

PREPROCESSING_DESCRIPTION = """
读取 CSV 后，程序按以下顺序整理数据：

1. 将文本、整数、浮点数、布尔值和标签转换为适合分析的数据类型；
2. 清理文本两端空白，并删除歌曲 ID、歌手、专辑或歌名缺失的记录；
3. 删除同一歌曲在同一标签下的重复记录；
4. 处理异常值：将超出合理范围的音频特征、流行度和非正歌曲时长转为缺失值；
5. 按 `track_id` 聚合唯一歌曲，同时保留歌曲出现过的全部流派；
6. 生成分钟时长、调式名称、节奏有效性和流行度等级等分析字段。

完整数据预处理后得到 **89,740 首唯一歌曲**和 **114 个流派与场景标签**。
同一首歌曲可能在原始数据中对应多个流派，这些流派会被合并，而不是被误删。
"""

ANALYSIS_DESCRIPTION = """
数据分析页面围绕四个问题组织结果：

1. **流派流行度：**哪些流派与场景标签在当前数据集中的流行度指标较高？
   页面使用平均值、中位数和 10% 截尾均值共同判断，减少极端歌曲的影响。
2. **流派特征画像：**不同流派在舞蹈性、能量、愉悦度、原声性和节奏上有何差异？
   页面使用雷达图和热力图展示流派之间的相对特征。
3. **特征与流行度：**哪些音频特征与歌曲流行度的关联更明显？
   页面同时报告 Pearson 线性相关和 Spearman 等级相关；相关不代表因果。
4. **显式内容比较：**显式与非显式内容歌曲的流行度分布是否不同？
   页面结合分组统计和箱线图比较样本数、中位数、四分位距与离群值。
"""

RECOMMENDATION_DESCRIPTION = """
推荐器属于**基于内容的推荐**。它不会读取真实用户的播放行为，而是比较当前
数据集中的歌曲特征：

- **音频相似度：**先对十项音频特征进行 z-score 标准化，使不同量纲的特征
  可以公平比较；再计算候选歌曲与种子歌曲的均方根距离
  `d = sqrt(mean((z(x) - z(t))²))`，并转换为 `S_audio = 1 / (1 + d)`。
  距离越小，音频相似度越高。
- **标签相似度：**使用 Jaccard 系数比较两首歌曲的标签集合，即交集大小除以
  并集大小；共享标签越多，`S_genre` 越高。
- **临时喜爱画像：**当前浏览器会话中选择的喜爱歌曲会组成临时画像。程序计算
  候选歌曲与每首喜爱歌曲的相似度，并取最相似 3 首的均值作为
  `S_favorite`；不足 3 首时使用全部有效喜爱歌曲。

默认最终匹配度为：

```text
GRADE = 0.55 × S_audio + 0.15 × S_genre + 0.30 × S_favorite
```

如果种子没有有效标签或当前没有有效喜爱歌曲，程序会移除对应信号并自动归一化
剩余权重。流派、显式内容和最低流行度筛选会先限制候选范围，流行度只在综合
匹配度相同时作为次级排序依据。
"""

LIMITATIONS_DESCRIPTION = """
- 数据集是一个**静态快照**，其中的 `popularity` 不代表 Spotify 当前的实时热度
  或实时排行榜，也不能代表平台全部歌曲和用户。
- 数据集不包含专辑封面、试听地址或完整音频，本项目暂不接入 Spotify Web API。
- 项目不提供登录、用户账户、持久化收藏或播放历史。临时喜爱歌曲只保存在当前
  Streamlit 浏览器会话中，刷新或会话结束后不保证保留。
- 推荐结果只表示音频特征、标签和临时喜爱画像的相似程度，不代表用户一定喜欢；
  项目不使用协同过滤、在线学习或真实用户行为数据。
- 所有分析只描述当前数据集中的关系，不能据此推断因果关系。
"""

FURTHER_READING_DESCRIPTION = """
- `README.md`：项目功能、数据字段、安装运行方式、目录结构和测试说明；
- `RECOMMENDER_DESIGN.md`：推荐公式、特征标准化、候选筛选、权重调参与算法限制；
- `项目开发计划_截至2026-08-13.md`：当前完成状态、剩余验收任务和交付计划。
"""


def render_about(_: pd.DataFrame) -> None:
    """展示项目的数据、分析、推荐方法和主要限制。"""
    st.title("ℹ️ 项目说明")
    st.write(
        "本项目使用 Spotify 歌曲数据完成清洗、标签画像、统计分析和相似歌曲推荐，"
        "仅用于课程学习与数据分析演示。"
    )

    st.subheader("数据来源与主要字段")
    st.markdown(DATASET_DESCRIPTION)

    st.subheader("数据如何预处理")
    st.markdown(PREPROCESSING_DESCRIPTION)

    st.subheader("四项数据分析")
    st.markdown(ANALYSIS_DESCRIPTION)

    st.subheader("推荐方法")
    st.markdown(RECOMMENDATION_DESCRIPTION)

    st.subheader("数据与功能限制")
    st.warning(
        "页面中的流行度、分析结论和推荐结果均来自静态数据集，"
        "不代表 Spotify 实时数据或真实用户偏好。"
    )
    st.markdown(LIMITATIONS_DESCRIPTION)

    st.subheader("进一步阅读")
    st.markdown(FURTHER_READING_DESCRIPTION)
