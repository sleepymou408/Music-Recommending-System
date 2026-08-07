import unittest

import pandas as pd

import tune_recommendation_weights as tuning

from test_music_recommender import make_recommendation_data


class WeightTuningTests(unittest.TestCase):
    def setUp(self):
        self.data = make_recommendation_data()

    def test_genre_hit_at_k(self):
        recommendations = self.data.loc[
            self.data["track_id"].isin(["one", "two"])
        ]

        score = tuning.genre_hit_at_k(("rock",), recommendations)

        self.assertEqual(score, 0.5)

    def test_grid_search_returns_every_valid_weight_pair(self):
        result = tuning.grid_search_weights(
            self.data,
            genre_weights=[0.0, 0.2],
            favorite_weights=[0.0, 0.2],
            n_seeds=2,
            n_favorites=1,
            top_n=2,
            features=["energy", "danceability"],
            random_state=7,
            verbose=False,
        )

        self.assertEqual(len(result), 4)
        self.assertTrue(result["genre_hit_at_k"].between(0, 1).all())

    def test_grid_search_rejects_empty_data(self):
        with self.assertRaisesRegex(ValueError, "data 不能为空"):
            tuning.grid_search_weights(pd.DataFrame())


if __name__ == "__main__":
    unittest.main()
