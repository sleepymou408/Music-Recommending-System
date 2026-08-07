# Spotify 流派画像与歌曲推荐系统

一个基于 **Spotify Tracks Dataset** 的课程项目，用于完成歌曲数据清洗、
流派与场景标签分析、歌曲搜索和基于内容的相似歌曲推荐。项目使用 Streamlit
提供网页入口，并通过 pandas、NumPy 和 Matplotlib 完成数据处理、推荐计算与
基础可视化。

> 当前版本已经完成数据预处理、歌曲搜索、相似歌曲推荐、基础流派统计、
> 流行度相关性分析，以及 Streamlit 应用骨架。标签画像、推荐和分析服务尚未
> 全部接入网页，部分页面目前仍是功能占位页。

## 课程目标

- 读取并清洗 Spotify 歌曲数据；
- 完成至少 4 项有实际意义的数据分析；
- 绘制至少 5 张内容清晰的可视化图表；
- 为全部流派与场景标签生成流行度统计和音频特征画像；
- 支持按歌曲名、歌手名或歌曲 ID 搜索歌曲；
- 根据种子歌曲的音频特征和流派信息推荐相似歌曲；
- 使用网页菜单统一调用各项功能。

## 已实现功能

### 数据预处理

`data_preprocessor.py` 提供完整的数据处理流程：

- 转换文本、整数、浮点数、布尔值和分类字段的数据类型；
- 清理关键字段缺失、空白文本、重复记录和越界数值；
- 将同一 `track_id` 对应的多个流派记录聚合为一首唯一歌曲；
- 保留歌曲所属的全部流派与场景标签；
- 生成歌曲时长、调式名称和流行度等级等分析字段。

### 歌曲搜索

`music_recommender.py` 支持：

- 按 `track_id` 精确搜索；
- 按歌曲名进行精确、开头和包含匹配；
- 按歌手名进行模糊匹配；
- 自动合并歌曲名和歌手名的搜索结果，并按匹配等级与流行度排序；
- 按 `track_id` 对搜索结果去重。

这些搜索能力已经在服务模块中实现，但尚未接入 Streamlit 的“智能推荐”页面。

### 相似歌曲推荐

用户可以选择一首种子歌曲，获取默认 30 首相似歌曲。当前推荐器会：

- 对音频特征进行标准化；
- 使用标准化特征的均方根距离计算音频相似度；
- 使用 Jaccard 系数计算流派相似度；
- 可选地将用户喜爱歌曲聚合为收藏画像；
- 综合音频、流派和收藏相似度进行排序；
- 支持流派、显式内容和最低流行度筛选；
- 排除种子歌曲，并默认排除同歌手的同名版本；
- 使用收藏画像时排除已经喜爱的歌曲；
- 使用 `track_id` 保证结果唯一；
- 仅在综合匹配度相同时使用流行度作为次级排序依据。

推荐器接受歌曲 ID、单行歌曲数据或自行构造的目标歌曲，并支持自定义特征、
返回数量、流派权重和收藏权重。当前版本没有内置风格预设。

### 流派统计与数据分析

当前分析模块已经实现：

- 114 个流派与场景标签的平均流行度、中位数、标准差和 10% 截尾均值；
- 各标签的平均舞蹈性、能量、语言性、原声性、器乐性、现场感、愉悦度和节奏；
- 音频特征与歌曲流行度的 Spearman、Pearson 相关系数；
- 音频特征与流行度相关性的基础条形图。

其余分析与图表仍在开发中。

## 网页应用

`app.py` 已经提供可运行的 Streamlit 应用入口，包括统一的数据加载与缓存、
数据文件错误提示、深色界面样式和五个菜单入口：

| 页面 | 当前状态 |
|---|---|
| 首页 | 已显示唯一歌曲数、标签数和流行度范围 |
| 标签探索 | 已支持选择标签，详细画像与代表歌曲待接入 |
| 智能推荐 | 页面骨架已完成，歌曲搜索与推荐服务待接入 |
| 数据分析 | 页面骨架已完成，统计结果与图表待接入 |
| 项目说明 | 已提供数据来源、启动命令和项目说明 |

当前网页不提供专辑封面、试听、持久化收藏或用户账户功能；收藏画像能力目前
只在推荐服务接口中提供。

## 推荐算法

音频特征首先进行 z-score 标准化，再计算各维差值的均方根：

```text
d(x, t) = sqrt(mean((z(x) - z(t))²))
S_audio = 1 / (1 + d(x, t))
```

其中，`x` 表示候选歌曲，`t` 表示种子歌曲，`z` 表示标准化后的特征。
流派相似度 `S_genre` 使用流派集合的 Jaccard 系数。提供喜爱歌曲时，程序会
计算候选歌曲与每首喜爱歌曲的音频和流派相似度，再取平均得到
`S_favorite`。最终匹配度为：

```text
GRADE = I(filter) × ((1 - g - f) × S_audio
                     + g × S_genre
                     + f × S_favorite)
```

`g` 是流派权重，`f` 是收藏画像权重，并且二者之和不能大于 1。
`I(filter)` 表示候选歌曲是否满足流派、显式内容和最低流行度筛选条件。

默认推荐特征包括：

- `danceability`
- `energy`
- `loudness`
- `speechiness`
- `acousticness`
- `instrumentalness`
- `liveness`
- `valence`
- `tempo`
- `duration_min`

匹配度只表示数据集中的音频特征、流派和可选收藏画像的相似程度，不代表用户
一定喜欢该歌曲。更完整的设计说明参见 `RECOMMENDER_DESIGN.md`。

## 数据集

项目使用 [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)。

| 项目 | 数值 |
|---|---:|
| 原始记录数 | 114,000 |
| 字段数 | 21 |
| 流派与场景标签数 | 114 |
| 唯一 `track_id` 数 | 89,741 |
| `popularity` 范围 | 0–100 |

数据集除 `rock`、`jazz` 等音乐流派外，也包含 `happy`、`study`、`sleep`
等情绪或使用场景，因此本项目统一称其为“流派与场景标签”。每个标签在原始
数据中恰好有 1,000 行，所以歌曲数量不能用于判断标签在真实市场中的流行程度。
项目中的流行度分析来自静态数据快照，不代表 Spotify 当前的实时热度。

主要字段如下：

| 字段 | 含义 |
|---|---|
| `track_id` | Spotify 歌曲唯一标识 |
| `artists` | 歌手名称 |
| `album_name` | 专辑名称 |
| `track_name` | 歌曲名称 |
| `popularity` | 数据集记录的歌曲流行度 |
| `duration_ms` | 歌曲时长，单位为毫秒 |
| `explicit` | 是否包含显式内容 |
| `danceability` | 舞蹈性 |
| `energy` | 能量感 |
| `loudness` | 响度 |
| `speechiness` | 语言或口语内容比例 |
| `acousticness` | 原声性 |
| `instrumentalness` | 器乐性 |
| `liveness` | 现场感 |
| `valence` | 音乐表达的积极、愉悦程度 |
| `tempo` | 节奏，单位为 BPM |
| `track_genre` | 流派或场景标签 |

`dataset.csv` 不提交到 Git 仓库。请从 Kaggle 下载数据集，并将文件放在
`app.py` 所在的项目根目录：

```text
Music-Recommending-System/
├── app.py
└── dataset.csv
```

## 技术栈

- Python
- pandas：数据读取、清洗、聚合和统计分析
- NumPy：特征标准化和推荐距离计算
- Matplotlib：基础统计图表
- Streamlit：网页交互界面
- unittest：自动化测试

## 项目结构

```text
Music-Recommending-System/
├── app.py                         # Streamlit 应用入口
├── data_preprocessor.py           # 数据读取、清洗与歌曲聚合
├── music_recommender.py           # 相似歌曲推荐和命令行入口
├── search_service.py              # 歌曲 ID、歌名和歌手搜索
├── recommender_utils.py           # 推荐共用常量、校验和格式化工具
├── tune_recommendation_weights.py # 推荐权重网格搜索工具
├── genre_service.py               # 流派统计与歌曲—流派关系展开
├── analysis_service.py            # 流行度相关性分析与基础图表
├── tests/
│   ├── test_data_services.py
│   ├── test_music_recommender.py
│   ├── test_search_service.py
│   └── test_tune_recommendation_weights.py
├── RECOMMENDER_DESIGN.md           # 推荐算法与调参设计说明
├── requirements.txt               # 固定版本的运行依赖
└── README.md
```

## 安装与运行

### 1. 获取项目

```bash
git clone https://github.com/sleepymou408/Music-Recommending-System.git
cd Music-Recommending-System
```

### 2. 安装依赖

```bash
python -m pip install -r requirements.txt
```

### 3. 准备数据

从 Kaggle 下载 `dataset.csv`，并将其放入项目根目录。

### 4. 启动网页

```bash
streamlit run app.py
```

浏览器通常会自动打开：

```text
http://localhost:8501
```

也可以在命令行中体验歌曲搜索和相似歌曲推荐：

```bash
python music_recommender.py
```

离线评估流派权重与收藏权重：

```bash
python tune_recommendation_weights.py
```

调参结果会写入未纳入 Git 的 `weight_grid_search_result.csv`。

## 自动化测试

运行：

```bash
python -m unittest discover -s tests -v
```

当前测试集包含 21 项测试，分别覆盖歌曲聚合、流派关系展开、搜索匹配与去重、
种子歌曲兼容、收藏画像、推荐筛选、异常参数和权重网格搜索。

## 当前开发状态

| 模块 | 状态 |
|---|---|
| 数据读取、类型转换与清洗 | 已完成 |
| 唯一歌曲聚合与多流派保留 | 已完成 |
| 歌曲名、歌手名和歌曲 ID 搜索 | 已完成，待接入网页 |
| 基于种子歌曲的相似推荐 | 已完成，待接入网页 |
| 收藏画像与推荐筛选 | 已完成服务接口，待接入网页 |
| 自定义目标歌曲推荐 | 支持构造目标歌曲，待接入网页 |
| 内置风格预设 | 不在当前版本范围内 |
| 流派统计 | 已完成基础版本 |
| 特征与流行度相关性分析 | 已完成基础版本 |
| 其他数据分析和图表 | 开发中 |
| Streamlit 应用入口与菜单 | 已完成 |
| Streamlit 各功能页面 | 开发中 |
| 自动化测试 | 已有 21 项，仍需补充网页和分析测试 |

## 后续计划

1. 将标签统计、数据描述、热门歌曲和典型歌曲接入“标签探索”页面；
2. 将歌曲搜索和相似推荐接入“智能推荐”页面；
3. 补齐至少 4 项数据分析和 5 张规范图表，并接入“数据分析”页面；
4. 增加完整预处理、数据分析和网页启动相关测试；
5. 完善输入校验、候选不足提示和异常处理。

## 数据与功能限制

- 数据集不包含专辑封面、试听地址或完整音频；
- 当前版本不接入 Spotify Web API，因此不提供真实封面和试听功能；
- 项目不包含登录、持久化收藏、播放历史或基于账户的个性化推荐；
- 推荐服务可以接收调用方提供的临时喜爱歌曲列表，但不会将其保存为用户数据；
- 推荐算法属于基于内容的推荐，不使用协同过滤或在线训练；
- 本项目仅用于课程学习与数据分析演示。
