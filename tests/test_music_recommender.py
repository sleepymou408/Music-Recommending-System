import unittest

import numpy as np
import pandas as pd

import data_preprocessor as dp
import genre_service as gs
import music_recommender as mr


class DataAggregationTests(unittest.TestCase):
    def test_aggregate_tracks_keeps_all_genres_and_unique_ids(self):
        data = pd.DataFrame(
            {
                "track_id": ["a", "a", "a", "b"],
                "track_name": ["Song A", "Song A", "Song A", "Song B"],
                "artists": ["Artist A", "Artist A", "Artist A", "Artist B"],
                "track_genre": ["rock", "indie", "rock", "pop"],
                "popularity": pd.Series([10, 20, 20, 30], dtype="Int64"),
            }
        )

        result = dp.aggregate_tracks(data).set_index("track_id")

        self.assertTrue(result.index.is_unique)
        self.assertEqual(result.loc["a", "track_genre"], ("indie", "rock"))
        self.assertEqual(result.loc["a", "popularity"], 20)

    def test_aggregate_tracks_rejects_conflicting_song_attributes(self):
        data = pd.DataFrame(
            {
                "track_id": ["a", "a"],
                "track_name": ["Song A", "Different Song"],
                "track_genre": ["rock", "indie"],
                "popularity": pd.Series([10, 10], dtype="Int64"),
            }
        )

        with self.assertRaisesRegex(ValueError, "歌曲属性存在冲突"):
            dp.aggregate_tracks(data)

    def test_expand_track_genres_restores_relations(self):
        data = pd.DataFrame(
            {
                "track_id": ["a", "b"],
                "track_genre": [("indie", "rock"), ("pop",)],
            }
        )

        result = gs.expand_track_genres(data)

        self.assertEqual(len(result), 3)
        self.assertFalse(result.duplicated(["track_id", "track_genre"]).any())
        self.assertEqual(
            set(result.loc[result["track_id"] == "a", "track_genre"]),
            {"indie", "rock"},
        )


class RecommenderTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            {
                "track_id": [
                    "seed",
                    "one",
                    "two",
                    "three",
                    "four",
                    "love-id",
                ],
                "track_name": [
                    "Seed Song",
                    "Close Rock",
                    "Close Jazz",
                    "Another Rock",
                    "Pop Song",
                    "Love",
                ],
                "artists": [
                    "Seed Artist",
                    "Artist One",
                    "Artist Two",
                    "Artist Three",
                    "Artist Four",
                    "Love Machine",
                ],
                "album_name": ["Album"] * 6,
                "track_genre": [
                    ("rock",),
                    ("rock",),
                    ("jazz",),
                    ("indie", "rock"),
                    ("pop",),
                    ("pop",),
                ],
                "popularity": pd.Series([50, 40, 90, 30, 60, 70], dtype="Int64"),
                "energy": [0.50, 0.51, 0.52, 0.60, 0.55, 0.80],
                "danceability": [0.50, 0.51, 0.52, 0.60, 0.55, 0.80],
            }
        )

    def test_search_deduplicates_song_matching_title_and_artist(self):
        result = mr.search(self.data, "love", top_n=10)

        self.assertTrue(result["track_id"].is_unique)
        self.assertEqual(result["track_id"].tolist(), ["love-id"])
        self.assertEqual(result.loc[0, "匹配方式"], "歌名-精确")

    def test_recommendation_is_unique_and_excludes_seed(self):
        result = mr.recommend_similar_songs(
            self.data,
            "seed",
            top_n=3,
            features=["energy", "danceability"],
            genre_weight=0.15,
        )

        self.assertEqual(len(result), 3)
        self.assertTrue(result["track_id"].is_unique)
        self.assertNotIn("seed", result["track_id"].tolist())
        self.assertTrue(
            np.isfinite(
                result[["匹配度", "音频相似度", "流派相似度"]]
                .to_numpy(dtype=float)
            ).all()
        )

    def test_recommendation_rejects_non_finite_weight(self):
        with self.assertRaisesRegex(ValueError, "有限数值"):
            mr.recommend_similar_songs(
                self.data,
                "seed",
                top_n=3,
                features=["energy", "danceability"],
                weights={"energy": float("nan")},
            )

    def test_recommendation_rejects_non_integer_top_n(self):
        with self.assertRaisesRegex(TypeError, "必须是整数"):
            mr.recommend_similar_songs(
                self.data,
                "seed",
                top_n=2.5,
                features=["energy", "danceability"],
            )


if __name__ == "__main__":
    unittest.main()
