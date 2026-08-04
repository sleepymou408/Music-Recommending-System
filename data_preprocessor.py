import pandas as pd

def load_data(file_name):
    df = pd.read_csv(file_name)
    return df

def handle_missing_values(df:pd.DataFrame,is_remove = True) -> pd.DataFrame:
    """删除关键歌曲信息缺失的记录。"""
    missing_count = df.isna().sum()
    row_count = len(df)
    if row_count == 0:
        missing_percent  = missing_count.astype(float)
    else:
        missing_percent = missing_count / row_count * 100

    result = pd.DataFrame({
        "缺失数量": missing_count,
        "缺失比例(%)": missing_percent.round(2)
    })

    result.index.name = "列名"

    print (
            result.loc[result["缺失数量"].gt(0)]
            .sort_values("缺失数量",ascending = False)
        )

    if is_remove:
        required_columns = [
            "track_id",
            "artists",
            "album_name",
            "track_name"
        ]
        cleaned_df = (
            df.dropna(subset = required_columns)
            .reset_index(drop = True)
        )
        print(f"因关键字段缺失，共删除 {row_count - len(cleaned_df)} 条数据！")
        return cleaned_df
    else:
        print("并未删除缺失数据！")
        return df

def remove_duplicates(df, subset = None):
    """根据指定字段删除重复数据。"""
    before_count = len(df)

    cleaned_df = df.drop_duplicates(
        subset=subset,
        keep="first",
        ignore_index=True
    )

    print(f"发现并移除了 {before_count - len(cleaned_df)} 条重复数据")
    return cleaned_df

def aggregate_tracks(df):
    """将同一 track_id 的多条流派记录合并为一条歌曲记录。

    合并规则：
    - track_genre：用元组保存歌曲出现过的全部流派；
    - popularity：优先使用众数，众数并列时取较大值；
    - 其他歌曲属性：经一致性检查后保留第一条。
    """
    df = df.copy()

    required_columns = {"track_id", "track_genre", "popularity"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"聚合歌曲时缺少字段：{sorted(missing_columns)}"
        )

    stable_columns = [
        column
        for column in df.columns
        if column not in {"track_id", "track_genre", "popularity"}
    ]

    if stable_columns:
        # 先对整行稳定属性进行哈希，只在发现冲突时才逐列诊断。
        # 相比对每个字符串列执行一次 GroupBy.nunique，这在完整数据集上
        # 能显著缩短预处理时间。
        stable_hashes = pd.util.hash_pandas_object(
            df[stable_columns],
            index=False,
        )
        unique_attribute_pairs = pd.DataFrame({
            "track_id": df["track_id"],
            "_stable_hash": stable_hashes,
        }).drop_duplicates()
        conflicting_mask = unique_attribute_pairs["track_id"].duplicated(
            keep=False
        )
        if conflicting_mask.any():
            conflicting_ids = unique_attribute_pairs.loc[
                conflicting_mask, "track_id"
            ].unique()
            conflicting_rows = df.loc[
                df["track_id"].isin(conflicting_ids)
            ]
            conflict_counts = (
                conflicting_rows.groupby(
                    "track_id", sort=False, observed=True
                )[stable_columns]
                .nunique(dropna=False)
                .gt(1)
                .sum()
            )
            conflict_counts = {
                column: int(count)
                for column, count in conflict_counts.items()
                if count
            }
            raise ValueError(
                "同一 track_id 的歌曲属性存在冲突："
                f"{conflict_counts}"
            )

    # 避免对近九万个 track_id 分组调用 Python 聚合函数；一次线性扫描
    # 收集流派在当前数据规模下更快，也能保持流派去重和稳定排序。
    genres_by_track = {}
    for track_id, genre in zip(df["track_id"], df["track_genre"]):
        if pd.isna(genre):
            continue
        genre = str(genre).strip()
        if genre:
            genres_by_track.setdefault(track_id, set()).add(genre)

    genre_mapping = pd.Series(
        {
            track_id: tuple(sorted(genres))
            for track_id, genres in genres_by_track.items()
        },
        name="track_genre",
        dtype="object",
    )
    all_track_ids = pd.Index(df["track_id"].drop_duplicates())
    missing_genre_ids = all_track_ids[~all_track_ids.isin(genre_mapping.index)]
    if len(missing_genre_ids):
        raise ValueError(
            "部分歌曲没有有效流派，示例 track_id："
            f"{missing_genre_ids.tolist()[:5]}"
        )
    empty_genres = genre_mapping.map(lambda genres: len(genres) == 0)
    if empty_genres.any():
        invalid_ids = genre_mapping.index[empty_genres].tolist()[:5]
        raise ValueError(
            "部分歌曲没有有效流派，示例 track_id："
            f"{invalid_ids}"
        )

    # 使用“众数优先，众数并列时取较大值”合并流行度。
    popularity_counts = (
        df.groupby(
            ["track_id", "popularity"],
            sort=False,
            observed=True,
            dropna=False,
        )
        .size()
        .rename("_count")
        .reset_index()
    )
    popularity_mapping = (
        popularity_counts.sort_values(
            ["_count", "popularity"],
            ascending=[False, False],
            kind="stable",
            na_position="last",
        )
        .drop_duplicates(subset="track_id", keep="first")
        .set_index("track_id")["popularity"]
    )

    tracks = (
        df.drop_duplicates(subset="track_id", keep="first")
        .set_index("track_id")
    )

    tracks["popularity"] = popularity_mapping
    tracks["track_genre"] = genre_mapping

    tracks["popularity"] = (
        tracks["popularity"]
        .round()
        .astype("Int64")
    )

    return tracks.reset_index()

def convert_data_types(df):
    """转换音乐数据各字段的类型，并返回新的 DataFrame。"""
    df = df.copy()

    # CSV 中保存下来的旧索引，不参与数据分析
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")

    text_columns = [
        "track_id",
        "artists",
        "album_name",
        "track_name"
    ]

    integer_columns = [
        "popularity",
        "duration_ms",
        "key",
        "mode",
        "time_signature"
    ]

    float_columns = [
        "danceability",
        "energy",
        "loudness",
        "speechiness",
        "acousticness",
        "instrumentalness",
        "liveness",
        "valence",
        "tempo"
    ]

    # 检查需要的字段是否存在
    required_columns = (
        text_columns
        + integer_columns
        + float_columns
        + ["explicit", "track_genre"]
    )

    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(f"数据中缺少字段：{sorted(missing_columns)}")

    # 文本类型
    for column in text_columns:
        df[column] = df[column].astype("string")
        df[column] = df[column].replace("",pd.NA)

    # 整数类型：Int64 允许保存缺失值
    for column in integer_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        ).astype("Int64")

    # 浮点数类型
    for column in float_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        ).astype("float64")

    # 布尔类型，兼容 True、False、1、0 等形式
    explicit_values = (
        df["explicit"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    df["explicit"] = explicit_values.map({
        "true": True,
        "false": False,
        "1": True,
        "0": False
    }).astype("boolean")

    # 音乐流派种类有限，适合使用 category
    df["track_genre"] = df["track_genre"].astype("category")

    return df

def clean_text_data(df):
    """清理文本字段两端的空格，并将空字符串转换为缺失值。"""
    df = df.copy()

    text_columns = [
        "track_id",
        "artists",
        "album_name",
        "track_name",
        "track_genre"
    ]

    for column in text_columns:
        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
        )

    # 清理文本后重新设置为分类类型
    df["track_genre"] = df["track_genre"].astype("category")
    return df

def validate_numeric_ranges(df):
    """检查数值字段的合理范围，并将异常值转换为缺失值。"""
    df = df.copy()

    valid_ranges = {
        "popularity": (0, 100),
        "danceability": (0, 1),
        "energy": (0, 1),
        "key": (0, 11),
        "mode": (0, 1),
        "speechiness": (0, 1),
        "acousticness": (0, 1),
        "instrumentalness": (0, 1),
        "liveness": (0, 1),
        "valence": (0, 1)
    }

    for column, (minimum, maximum) in valid_ranges.items():
        invalid = (
            df[column].notna()
            & ~df[column].between(minimum, maximum)
        )

        if invalid.any():
            print(f"{column} 中发现 {invalid.sum()} 个超出范围的值")
            df.loc[invalid, column] = pd.NA

    invalid_duration = df["duration_ms"].notna() & df["duration_ms"].le(0)
    if invalid_duration.any():
        print(f"duration_ms 中发现 {invalid_duration.sum()} 个非正数")
        df.loc[invalid_duration, "duration_ms"] = pd.NA

    # tempo=0 可能表示没有明显节拍，因此不直接视为异常值
    invalid_tempo = df["tempo"].notna() & df["tempo"].lt(0)
    if invalid_tempo.any():
        print(f"tempo 中发现 {invalid_tempo.sum()} 个负数")
        df.loc[invalid_tempo, "tempo"] = pd.NA

    valid_time_signatures = [0, 1, 3, 4, 5]
    invalid_time_signature = (
        df["time_signature"].notna()
        & ~df["time_signature"].isin(valid_time_signatures)
    )
    if invalid_time_signature.any():
        print(
            "time_signature 中发现 "
            f"{invalid_time_signature.sum()} 个异常值"
        )
        df.loc[invalid_time_signature, "time_signature"] = pd.NA

    return df

def create_analysis_features(df):
    """创建便于数据分析和可视化使用的衍生字段。"""
    df = df.copy()

    df["duration_min"] = df["duration_ms"] / 60000
    df["mode_name"] = (
        df["mode"]
        .map({0: "小调", 1: "大调"})
        .astype("category")
    )
    df["has_tempo"] = df["tempo"].gt(0)
    df["popularity_level"] = pd.cut(
        df["popularity"],
        bins=[-1, 20, 50, 75, 100],
        labels=["低", "一般", "较高", "热门"]
    )

    return df

def preprocess_data(file_path):
    """读取并完成音乐数据的全部预处理工作。"""
    print(f"正在读取数据：{file_path}")
    df = load_data(file_path)
    original_count = len(df)

    # 类型转换可能产生新的缺失值，因此应先于缺失值处理
    df = convert_data_types(df)
    df = clean_text_data(df)
    df = validate_numeric_ranges(df)
    df = handle_missing_values(df, is_remove=True)

    # 同一首歌曲可以属于不同流派，只删除同一流派中的重复记录
    df = remove_duplicates(
        df,
        subset=["track_id", "track_genre"]
    )

    df = aggregate_tracks(df)

    df = create_analysis_features(df)
    df = df.reset_index(drop=True)

    print(
        f"数据预处理完成：原始 {original_count} 行，"
        f"处理后 {len(df)} 首唯一歌曲，"
        f"共合并 {original_count - len(df)} 行重复歌曲记录"
    )

    return df
