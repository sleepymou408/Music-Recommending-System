import data_preprocessor as dp
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import preset as ps

plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定无衬线字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

RECOMMENDATION_FACTORS = ps.AUDIO_FEATURES + ["popularity"]

# 搜索结果需要展示的字段
SEARCH_COLUMNS = ["track_id", "track_name", "artists", "album_name", "popularity"]

# 统一搜索结果中不同匹配方式的排序优先级
MATCH_PRIORITY = {
    "歌名-精确": 0,
    "歌名-开头": 1,
    "歌手": 2,
    "歌名-包含": 3,
}


def _prepare_search_base(df):
    """提取搜索所需字段。

    同一首歌会因属于多个流派而在数据集中出现多次，
    搜索时每首歌只保留一条记录。
    """
    return df[SEARCH_COLUMNS].copy()


def _normalize_keyword(query):
    """清理用户输入，忽略大小写和首尾空格。"""
    return str(query).strip().casefold()


def search_by_id(df, query):
    """按 track_id 精确搜索歌曲。"""
    base = _prepare_search_base(df)
    track_id = str(query).strip()

    result = base.loc[base["track_id"] == track_id].copy()
    result["匹配方式"] = "ID"
    return result.reset_index(drop=True)


def search_by_track_name(df, query):
    """按歌名模糊搜索歌曲。

    支持不完整歌名，匹配优先级为：精确匹配 > 开头匹配 > 包含匹配，
    同一优先级内按流行度从高到低排序。
    """
    base = _prepare_search_base(df)
    keyword = _normalize_keyword(query)
    if not keyword:
        result = base.iloc[0:0].copy()
        result["匹配方式"] = pd.Series(dtype="string")
        return result

    names = base["track_name"].fillna("").str.casefold()
    contains = names.str.contains(keyword, na=False, regex=False)

    result = base.loc[contains].copy()
    matched_names = names.loc[contains]
    result["匹配方式"] = np.select(
        [
            matched_names == keyword,
            matched_names.str.startswith(keyword),
        ],
        ["歌名-精确", "歌名-开头"],
        default="歌名-包含",
    )
    result["_priority"] = result["匹配方式"].map(MATCH_PRIORITY)
    result = (
        result.sort_values(["_priority", "popularity"], ascending=[True, False])
        .drop(columns="_priority")
        .reset_index(drop=True)
    )
    return result


def search_by_artist(df, query):
    """按歌手名模糊搜索歌曲，结果按歌曲流行度从高到低排序。"""
    base = _prepare_search_base(df)
    keyword = _normalize_keyword(query)
    if not keyword:
        result = base.iloc[0:0].copy()
        result["匹配方式"] = pd.Series(dtype="string")
        return result

    artists = base["artists"].fillna("").str.casefold()
    mask = artists.str.contains(keyword, na=False, regex=False)

    result = base.loc[mask].copy()
    result["匹配方式"] = "歌手"
    result = (
        result.sort_values("popularity", ascending=False)
        .reset_index(drop=True)
    )
    return result


def search(df, query, top_n=10):
    """统一搜索入口：输入歌名(可不完整)track_id 或歌手名。

    先尝试 track_id 精确匹配；未命中时综合歌名和歌手的模糊匹配结果，
    按 MATCH_PRIORITY 中的匹配方式排序，同组内按流行度从高到低排序。
    """
    id_hits = search_by_id(df, query)
    if not id_hits.empty:
        return id_hits.head(top_n)

    combined = pd.concat(
        [search_by_track_name(df, query), search_by_artist(df, query)],
        ignore_index=True,
    )
    if combined.empty:
        return combined

    combined["_priority"] = combined["匹配方式"].map(MATCH_PRIORITY)
    combined = (
        combined.sort_values(["_priority", "popularity"], ascending=[True, False])
        .drop(columns="_priority")
        .head(top_n)
        .reset_index(drop=True)
    )
    return combined


def recommend_similar_songs(
    df,
    seed_track_id,
    top_n=30,
    max_per_artist=2,
    features=None,
    weights=None,
    exclude_same_title=True,
):
    """根据种子歌曲的音频特征推荐相似歌曲（Top-N）。

    使用加权欧氏距离衡量候选歌曲与种子歌曲的特征差异：

        d(x, t) = sqrt(Σ wᵢ(zᵢ(x) - zᵢ(t))² / Σ wᵢ)

    其中 z 为标准化（z-score）后的特征，w 为特征权重。

    参数:
        df: 经 data_preprocessor.preprocess_data 处理后的数据。
        seed_track_id: 种子歌曲的 track_id，可从搜索结果中获取。
        top_n: 推荐数量，默认 30。
        max_per_artist: 同一歌手（按第一歌手计）最多推荐的歌曲数。
        features: 参与距离计算的特征列表，默认 RECOMMENDATION_FACTORS。
            若希望流行度仅用于次要排序而不影响距离，可传入
            preset.AUDIO_FEATURES。
        weights: 特征权重字典，未指定的特征权重为 1。
        exclude_same_title: 是否排除与种子歌曲同名同歌手的其他版本。

    返回:
        按匹配度从高到低排序的 DataFrame。匹配度仅表示音频特征的
        相似程度，不代表用户一定喜欢。
    """
    if top_n < 1:
        raise ValueError("top_n 必须大于等于 1")
    if max_per_artist < 1:
        raise ValueError("max_per_artist 必须大于等于 1")

    features = list(features) if features is not None else RECOMMENDATION_FACTORS
    weights = dict(weights) if weights is not None else {}

    unknown_weight_keys = set(weights) - set(features)
    if unknown_weight_keys:
        raise ValueError(f"权重中包含未知特征：{sorted(unknown_weight_keys)}")
    if any(weight < 0 for weight in weights.values()):
        raise ValueError("特征权重不能为负数")

    missing_columns = set(features) - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"数据中缺少推荐所需字段：{sorted(missing_columns)}，"
            "请先使用 data_preprocessor.preprocess_data 处理数据"
        )

    # 使用 track_id 判断歌曲唯一性，并清除推荐特征缺失的记录
    pool = df.drop_duplicates(subset="track_id", keep="first")
    pool = pool.dropna(subset=features)

    seed_track_id = str(seed_track_id).strip()
    is_seed = (pool["track_id"] == seed_track_id).to_numpy()
    if not is_seed.any():
        raise ValueError(
            f"没有找到 track_id 为 {seed_track_id} 的歌曲，"
            "或其推荐特征存在缺失值"
        )

    # 将种子歌曲与候选歌曲统一到相同尺度
    feature_matrix = pool[features].to_numpy(dtype=float)
    mean = feature_matrix.mean(axis=0)
    std = feature_matrix.std(axis=0)
    std[std == 0] = 1.0  # 无波动的特征不参与距离计算
    standardized = (feature_matrix - mean) / std

    weight_vector = np.array([weights.get(name, 1.0) for name in features])
    if weight_vector.sum() == 0:
        raise ValueError("至少需要一个权重为正的特征参与距离计算")

    differences = standardized - standardized[is_seed][0]
    distances = np.sqrt(
        (differences ** 2 * weight_vector).sum(axis=1) / weight_vector.sum()
    )

    result = pool[SEARCH_COLUMNS].copy()
    result["_distance"] = distances

    # 排除种子歌曲本身，以及同名同歌手的其他版本
    result = result.loc[~is_seed]
    if exclude_same_title:
        seed = pool.loc[is_seed].iloc[0]
        same_title = (
            (result["track_name"] == seed["track_name"])
            & (result["artists"] == seed["artists"])
        )
        result = result.loc[~same_title]

    # 距离越近越相似，距离相同时流行度高的在前
    result = result.sort_values(
        ["_distance", "popularity"], ascending=[True, False]
    )

    # 歌手多样性调整：避免推荐结果被单一歌手大量占据
    artist_counts = {}
    kept_indices = []
    for row in result.itertuples():
        main_artist = str(row.artists).split(";")[0]
        if artist_counts.get(main_artist, 0) >= max_per_artist:
            continue
        artist_counts[main_artist] = artist_counts.get(main_artist, 0) + 1
        kept_indices.append(row.Index)
        if len(kept_indices) >= top_n:
            break

    result = result.loc[kept_indices]
    result["匹配度"] = (100 / (1 + result["_distance"])).round(1)
    result = result.drop(columns="_distance").reset_index(drop=True)
    return result


def print_search_results(results):
    """在控制台打印搜索或推荐结果。"""
    if results.empty:
        print("没有找到匹配的歌曲，请换个关键词试试。")
        return

    display = results.rename(columns={
        "track_id": "ID",
        "track_name": "歌名",
        "artists": "歌手",
        "album_name": "专辑",
        "popularity": "流行度",
    })
    display.insert(0, "序号", range(1, len(display) + 1))
    print(display.to_string(index=False))


if __name__ == "__main__":
    data = dp.preprocess_data("dataset.csv")

    while True:
        query = input("\n请输入歌名、歌手名或 track_id（直接回车退出）：").strip()
        if not query:
            break

        results = search(data, query)
        print_search_results(results)
        if results.empty:
            continue

        choice = input("输入序号获取相似歌曲推荐（直接回车跳过）：").strip()
        if not choice.isdigit() or not 1 <= int(choice) <= len(results):
            continue

        seed = results.iloc[int(choice) - 1]
        print(f"\n与《{seed['track_name']}》风格相似的 30 首歌曲：")
        print_search_results(recommend_similar_songs(data, seed["track_id"]))
