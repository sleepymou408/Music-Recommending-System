import pandas as pd
import matplotlib.pyplot as plt
import data_preprocessor as dp

plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定无衬线字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

POPULARITY_FEATURES = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "duration_min"
]


def analyze_popularity_factors(df):
    """分析各音频特征与歌曲流行度之间的相关性。"""
    data = (
        df.drop_duplicates(subset=["track_id"])
        .dropna(
            subset=POPULARITY_FEATURES + ["popularity"]
        )
    )

    correlation_data = data[
        POPULARITY_FEATURES + ["popularity"]
    ]

    spearman = (
        correlation_data
        .corr(method="spearman")["popularity"]
        .drop("popularity")
    )

    pearson = (
        correlation_data
        .corr(method="pearson")["popularity"]
        .drop("popularity")
    )

    result = pd.DataFrame({
        "Spearman相关系数": spearman,
        "Pearson相关系数": pearson
    })

    result["相关系数绝对值"] = (
        result["Spearman相关系数"].abs()
    )

    result["关联方向"] = result["Spearman相关系数"].map(
        lambda value: (
            "正相关" if value > 0
            else "负相关" if value < 0
            else "无明显相关"
        )
    )

    def classify_strength(value):
        value = abs(value)

        if value < 0.1:
            return "很弱"
        if value < 0.3:
            return "弱"
        if value < 0.5:
            return "中等"
        return "强"

    result["关联强度"] = (
        result["Spearman相关系数"]
        .map(classify_strength)
    )

    return (
        result
        .sort_values(
            "相关系数绝对值",
            ascending=False
        )
        .round(4)
    )

def plot_popularity_factors(result):
    plot_data = (
        result.reset_index()
        .rename(columns={"index": "音频特征"})
    )

    colors = plot_data["Spearman相关系数"].map(
        lambda value: "#D95F5F" if value < 0 else "#4C72B0"
    )

    plt.figure(figsize=(10, 6))

    plt.barh(
        plot_data["音频特征"],
        plot_data["Spearman相关系数"],
        color=colors
    )

    plt.axvline(
        x=0,
        color="black",
        linewidth=0.8
    )

    plt.title("音频特征与歌曲流行度的相关性")
    plt.xlabel("Spearman 相关系数")
    plt.ylabel("音频特征")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    df = dp.preprocess_data("dataset.csv")
    popularity_factors = analyze_popularity_factors(df)
    plot_popularity_factors(popularity_factors)