# 推荐算法设计

## 1. 模块职责

推荐相关代码按职责拆分为四个模块：

- `search_service.py`：按 `track_id`、歌曲名或歌手名搜索歌曲；
- `recommender_utils.py`：保存默认特征，并提供参数校验、数据规范化和输出工具；
- `music_recommender.py`：计算相似度、应用筛选条件并返回 Top-N 推荐；
- `tune_recommendation_weights.py`：离线评估流派权重和收藏画像权重。

`music_recommender.py` 继续导出原有搜索函数，避免已有调用方因为模块拆分而立即
失效。新代码可以直接从 `search_service.py` 导入搜索接口。

## 2. 输入数据

推荐器要求候选曲库已经通过 `data_preprocessor.preprocess_data()` 处理，确保：

- 一行只对应一个唯一的 `track_id`；
- 同一歌曲的多个流派已经聚合为元组；
- 推荐特征已经转换为数值；
- `duration_min` 等派生字段已经生成。

种子歌曲支持三种形式：

1. 曲库中的 `track_id`；
2. 一行 `pandas.Series`；
3. 恰好一行的 `pandas.DataFrame`。

第二、三种形式可以来自搜索结果，也可以由网页根据用户调节的特征构造，因此
推荐器不要求种子歌曲一定已经存在于数据集中。

## 3. 音频相似度

默认使用以下特征：

```text
danceability, energy, loudness, speechiness, acousticness,
instrumentalness, liveness, valence, tempo, duration_min
```

不同特征的量纲差异较大，因此先根据候选曲库的均值和标准差进行 z-score
标准化，再计算候选歌曲 `x` 与种子歌曲 `t` 的均方根距离：

```text
d(x, t) = sqrt(mean((z(x) - z(t))²))
S_audio = 1 / (1 + d(x, t))
```

`S_audio` 越接近 1，表示两首歌曲在所选音频特征上越相似。调用方可以选择参与
计算的特征，但当前版本不为单个特征设置独立权重。

## 4. 流派相似度

一首歌曲可以属于多个流派或场景标签。流派相似度使用两个标签集合的 Jaccard
系数：

```text
S_genre(A, B) = |A ∩ B| / |A ∪ B|
```

没有共同标签时相似度为 0；标签集合完全一致时相似度为 1。

## 5. 收藏画像

调用方可以通过 `favorites` 传入一首或多首临时喜爱歌曲。程序先按 `track_id`
去重。对每个候选歌曲，分别计算其与每首喜爱歌曲的音频相似度和流派相似度，
默认取最相似的 3 首收藏的平均值：

```text
S_one(x, favorite) = (S_audio(x, favorite) +
                      S_genre(x, favorite)) / 2
S_favorite(x) = mean(top-3(S_one(x, favorite)))
```

收藏歌曲没有流派时，`S_one` 只使用音频相似度，不会因为缺失流派而除以 2。
`favorite_top_k` 可以调整聚合数量；收藏不足 3 首时使用全部有效收藏。

喜爱歌曲本身不会再次出现在推荐结果中。此功能只消费调用方提供的数据，不负责
登录、收藏持久化或用户账户管理。

## 6. 最终匹配度与筛选

最终匹配度为：

```text
GRADE = I(filter) × ((1 - g - f) × S_audio
                     + g × S_genre
                     + f × S_favorite)
```

其中：

- `g` 是 `genre_weight`，范围为 0 到 1；
- `f` 是 `favorite_weight`，范围为 0 到 1；
- `g + f` 不能大于 1；
- 默认 `g=0.15`、`f=0.30`、音频权重为 `0.55`；
- 没有种子流派或有效收藏时，程序移除对应信号并归一化剩余权重；
- `I(filter)` 表示候选歌曲是否满足全部筛选条件。

可用筛选条件包括：

- 一个或多个流派；
- 排除显式内容；
- 最低流行度。

程序先按规范化后的“歌名 + 歌手”识别跨专辑的同一首歌，只保留流行度最高的
发行版本；流行度相同时按 `track_id` 升序稳定选择。程序还会排除种子歌曲及其
其他专辑版本，并继续使用 `track_id` 作为最终记录标识。结果先按最终匹配度降序
排列，匹配度相同时依次使用流行度、音频距离和 `track_id` 保证稳定排序。

程序会对全部有效候选计算综合得分，不使用只基于音频距离的预截断。候选按
`chunk_size` 分块计算，以限制“候选 × 收藏 × 特征”矩阵的峰值内存；分块不会
改变全局 Top-N。调用方还可以使用 `max_tracks_per_artist` 和
`max_tracks_per_album` 对最终结果应用可选的多样性限制。

多次推荐时，可以先调用 `build_recommendation_index()` 预计算标准化矩阵和流派
集合，再把 `RecommendationIndex` 传给推荐函数。命令行入口和离线调参脚本已经
复用该索引，避免重复处理全曲库。

## 7. 权重网格搜索

仓库没有真实用户反馈，无法直接优化点击率、收藏率或长期满意度。
`tune_recommendation_weights.py` 因此使用流派命中率作为代理指标：

```text
genre_hit@K = Top-K 中与种子歌曲至少共享一个流派的歌曲数 / K
```

调参脚本会：

1. 从曲库随机抽取一组种子歌曲；
2. 为每首种子歌曲构造一组伪收藏；
3. 枚举满足 `g + f <= 1` 的权重组合；
4. 计算每组参数的平均流派命中率；
5. 将结果写入 `weight_grid_search_result.csv`。

在修正全候选评分和 Top-3 收藏聚合后，使用 40 个种子、每个种子 5 首伪收藏、
Top-30 重新搜索得到多组并列最优参数。按脚本的稳定排序规则，当前默认选择：

```text
genre_weight = 0.15
favorite_weight = 0.30
audio_weight = 0.55
genre_hit@30 = 1.0000
```

由于多组参数均达到 1.0000，且流派命中率本身偏向同流派结果，这组参数只能作为
当前代理指标下的默认值，不能解释为真实用户满意度的唯一最优解。

运行命令：

```bash
python tune_recommendation_weights.py
```

## 8. 局限性

- Spotify 音频特征不能完整表达旋律、编曲、歌词和主观听感；
- 流派命中率只衡量标签一致性，不等于真实用户满意度；
- 伪收藏不是真实行为数据，网格搜索结果只能作为初始参数参考；
- 数据集是静态快照，`popularity` 不代表当前实时热度；
- 当前算法属于基于内容的推荐，不是协同过滤，也不会在线训练。
