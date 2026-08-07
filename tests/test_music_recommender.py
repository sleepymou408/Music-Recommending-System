import unittest

import numpy as np
import pandas as pd

import music_recommender as recommender
import search_service as search


def make_recommendation_data():
    return pd.DataFrame(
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
            "popularity": pd.Series(
                [50, 40, 90, 30, 60, 70], dtype="Int64"
            ),
            "explicit": pd.Series(
                [False, False, True, False, False, False], dtype="boolean"
            ),
            "energy": [0.50, 0.51, 0.52, 0.60, 0.55, 0.80],
            "danceability": [0.50, 0.51, 0.52, 0.60, 0.55, 0.80],
        }
    )


class RecommenderTests(unittest.TestCase):
    def setUp(self):
        self.data = make_recommendation_data()
        self.features = ["energy", "danceability"]

    def recommend(self, seed="seed", **kwargs):
        return recommender.recommend_similar_songs(
            self.data,
            seed,
            features=self.features,
            **kwargs,
        )

    def test_recommendation_accepts_track_id_and_excludes_seed(self):
        result = self.recommend(top_n=3)

        self.assertEqual(len(result), 3)
        self.assertTrue(result["track_id"].is_unique)
        self.assertNotIn("seed", result["track_id"].tolist())
        self.assertTrue(
            np.isfinite(
                result[["匹配度", "音频相似度", "流派相似度"]]
                .to_numpy(dtype=float)
            ).all()
        )

    def test_recommendation_accepts_series_seed(self):
        seed = self.data.loc[self.data["track_id"] == "seed"].iloc[0]

        result = self.recommend(seed=seed, top_n=2)

        self.assertEqual(len(result), 2)
        self.assertNotIn("seed", result["track_id"].tolist())

    def test_recommendation_enriches_search_result_seed(self):
        seed = search.search(self.data, "seed", top_n=1).iloc[0]

        result = self.recommend(seed=seed, top_n=2)

        self.assertEqual(len(result), 2)
        self.assertNotIn("seed", result["track_id"].tolist())

    def test_recommendation_uses_favorites_and_excludes_them(self):
        favorite = self.data.loc[self.data["track_id"] == "four"]

        result = self.recommend(
            top_n=3,
            favorites=favorite,
            favorite_weight=0.3,
        )

        self.assertIn("喜爱相似度", result.columns)
        self.assertNotIn("four", result["track_id"].tolist())

    def test_recommendation_applies_genre_filter(self):
        result = self.recommend(top_n=5, genres=["rock"])

        self.assertEqual(set(result["track_id"]), {"one", "three"})

    def test_recommendation_excludes_explicit_tracks(self):
        result = self.recommend(top_n=5, exclude_explicit=True)

        self.assertNotIn("two", result["track_id"].tolist())

    def test_recommendation_applies_minimum_popularity(self):
        result = self.recommend(top_n=5, min_popularity=60)

        self.assertTrue((result["popularity"] >= 60).all())

    def test_empty_filtered_result_keeps_score_columns(self):
        result = self.recommend(top_n=5, min_popularity=100)

        self.assertTrue(result.empty)
        self.assertTrue(
            {"匹配度", "音频相似度", "流派相似度"}
            <= set(result.columns)
        )

    def test_recommendation_rejects_invalid_combined_weights(self):
        with self.assertRaisesRegex(ValueError, "不能大于 1"):
            self.recommend(
                genre_weight=0.7,
                favorite_weight=0.4,
            )

    def test_recommendation_rejects_non_integer_top_n(self):
        with self.assertRaisesRegex(TypeError, "必须是整数"):
            self.recommend(top_n=2.5)

    def test_recommendation_rejects_unknown_track_id(self):
        with self.assertRaisesRegex(ValueError, "没有找到"):
            self.recommend(seed="missing")


if __name__ == "__main__":
    unittest.main()
