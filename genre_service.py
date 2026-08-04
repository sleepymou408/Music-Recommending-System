import pandas as pd

AUDIO_FEATURES = [
    "danceability",
    "energy",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo"
]


def expand_track_genres(df):
    """将歌曲的流派元组展开为一行一个“歌曲—流派”关系。"""
    required_columns = {"track_id", "track_genre"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"流派分析缺少字段：{sorted(missing_columns)}"
        )

    data = (
        df.explode("track_genre", ignore_index=True)
        .dropna(subset=["track_genre"])
        .drop_duplicates(subset=["track_id", "track_genre"])
        .reset_index(drop=True)
    )
    data["track_genre"] = data["track_genre"].astype("category")
    return data


def analyze_genres_comprehensively(
    df,
    trim_ratio=0.1
):
    """计算各流派的流行度指数和平均音频特征。"""
    if not 0 <= trim_ratio < 0.5:
        raise ValueError("trim_ratio 必须大于等于 0 且小于 0.5")

    data = expand_track_genres(df)

    genre_group = data.groupby(
        "track_genre",
        observed=True
    )

    # 流行度统计
    popularity_result = genre_group.agg(
        歌曲数量=("track_id", "nunique"),
        平均流行度=("popularity", "mean"),
        流行度中位数=("popularity", "median"), # 这意味着整个流派的流行程度
        流行度标准差=("popularity", "std")
    )

    def trimmed_mean(values):
        """去除两端各 trim_ratio 比例的数值后计算平均数。"""
        values = values.dropna().sort_values()
        trim_count = int(len(values) * trim_ratio)

        if trim_count == 0:
            return values.mean()

        return values.iloc[trim_count:-trim_count].mean()

    # 截尾平均流行度
    popularity_result["截尾平均流行度"] = (
        genre_group["popularity"].apply(trimmed_mean)
    )
    popularity_result["流行度指数"] = (
        popularity_result["截尾平均流行度"] 
    )

    # 各流派的平均音频特征
    genre_features = (
        genre_group[AUDIO_FEATURES]
        .mean()
        .add_prefix("平均_")
    )

    result = popularity_result.join(genre_features)

    # 生成排名
    result["流行度排名"] = (
        result["流行度指数"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    # 相对流行度等级
    result["流行度等级"] = pd.qcut(
        result["流行度指数"].rank(method="first"),
        q=4,
        labels=["较低", "一般", "较高", "热门"]
    )

    return (
        result
        .sort_values("流行度指数", ascending=False)
        .round(3)
    )

