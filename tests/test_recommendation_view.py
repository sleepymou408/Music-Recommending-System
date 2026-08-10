import unittest

from recommender_utils import RECOMMENDATION_FACTORS
from views.recommendation import build_custom_seed


def make_feature_values() -> dict[str, float]:
    return {
        "danceability": 0.8,
        "energy": 0.7,
        "loudness": -7.5,
        "speechiness": 0.1,
        "acousticness": 0.2,
        "instrumentalness": 0.05,
        "liveness": 0.15,
        "valence": 0.6,
        "tempo": 128.0,
        "duration_min": 3.5,
    }


class RecommendationViewTests(unittest.TestCase):
    def test_custom_seed_contains_every_recommendation_feature_without_id(self):
        seed = build_custom_seed(
            make_feature_values(),
            ["pop", "dance", "pop"],
        )

        self.assertNotIn("track_id", seed.index)
        self.assertEqual(seed["track_name"], "自定义目标歌曲")
        self.assertEqual(seed["track_genre"], ("pop", "dance"))
        self.assertTrue(set(RECOMMENDATION_FACTORS) <= set(seed.index))
        self.assertEqual(seed["tempo"], 128.0)

    def test_custom_seed_allows_empty_genres_and_slider_boundaries(self):
        values = make_feature_values()
        values.update(
            {
                "danceability": 0.0,
                "energy": 1.0,
                "loudness": -60.0,
                "tempo": 250.0,
                "duration_min": 15.0,
            }
        )

        seed = build_custom_seed(values, [])

        self.assertEqual(seed["track_genre"], ())
        self.assertEqual(seed["danceability"], 0.0)
        self.assertEqual(seed["energy"], 1.0)

    def test_custom_seed_rejects_missing_or_out_of_range_features(self):
        missing = make_feature_values()
        missing.pop("tempo")
        with self.assertRaisesRegex(ValueError, "缺少推荐特征"):
            build_custom_seed(missing, [])

        out_of_range = make_feature_values()
        out_of_range["danceability"] = 1.1
        with self.assertRaisesRegex(ValueError, "舞蹈性必须在"):
            build_custom_seed(out_of_range, [])


if __name__ == "__main__":
    unittest.main()
