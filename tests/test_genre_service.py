import unittest

import pandas as pd

import genre_service as genres


def make_genre_data():
    rows = []
    specifications = [
        ("rock-low", ("rock",), 20, 0.40, False),
        ("rock-center", ("rock", "study"), 50, 0.50, False),
        ("rock-popular", ("rock",), 90, 0.60, True),
        ("jazz-one", ("jazz",), 45, 0.25, False),
        ("pop-one", ("pop",), 75, 0.75, True),
        ("sleep-one", ("sleep",), 30, 0.10, False),
        ("party-one", ("party",), 80, 0.90, True),
    ]
    for track_id, track_genre, popularity, value, explicit in specifications:
        rows.append(
            {
                "track_id": track_id,
                "track_name": track_id.replace("-", " ").title(),
                "artists": f"Artist {track_id}",
                "album_name": f"Album {track_id}",
                "track_genre": track_genre,
                "popularity": popularity,
                "duration_min": 3.0 + value,
                "explicit": explicit,
                "danceability": value,
                "energy": value,
                "speechiness": value / 2,
                "acousticness": 1 - value,
                "instrumentalness": value / 3,
                "liveness": value / 2,
                "valence": value,
                "tempo": 70 + value * 100,
            }
        )
    return pd.DataFrame(rows)


class GenreServiceTests(unittest.TestCase):
    def setUp(self):
        self.data = make_genre_data()

    def test_list_and_lookup_genres_are_stable_and_case_insensitive(self):
        available = genres.list_genres(self.data)
        resolved, tracks = genres.get_genre_tracks(self.data, " ROCK ")

        self.assertEqual(
            available,
            ["jazz", "party", "pop", "rock", "sleep", "study"],
        )
        self.assertEqual(resolved, "rock")
        self.assertEqual(len(tracks), 3)
        self.assertTrue(tracks["track_id"].is_unique)

    def test_genre_detail_contains_metrics_description_and_unique_tracks(self):
        detail = genres.build_genre_detail(
            self.data, "rock", popular_n=2, typical_n=2
        )

        self.assertEqual(detail["genre"], "rock")
        self.assertEqual(int(detail["metrics"]["歌曲数量"]), 3)
        self.assertIn("平均BPM", detail["metrics"].index)
        self.assertEqual(
            detail["radar_profile"].index.tolist(),
            ["舞蹈性", "能量", "愉悦度", "原声性", "节奏"],
        )
        self.assertIn("`rock` 标签", detail["description"])
        self.assertTrue(detail["popular_tracks"]["track_id"].is_unique)
        self.assertTrue(detail["typical_tracks"]["track_id"].is_unique)

    def test_popular_and_typical_tracks_use_different_selection_rules(self):
        popular = genres.get_popular_tracks(self.data, "rock", top_n=3)
        typical = genres.get_typical_tracks(self.data, "rock", top_n=3)

        self.assertEqual(popular.loc[0, "track_id"], "rock-popular")
        self.assertEqual(typical.loc[0, "track_id"], "rock-center")
        self.assertTrue(typical["典型度"].between(0, 100).all())

    def test_small_genre_returns_all_available_tracks(self):
        detail = genres.build_genre_detail(
            self.data, "jazz", popular_n=10, typical_n=10
        )

        self.assertEqual(len(detail["popular_tracks"]), 1)
        self.assertEqual(len(detail["typical_tracks"]), 1)

    def test_description_rules_reflect_contrasting_audio_profiles(self):
        party_description = genres.build_genre_detail(
            self.data, "party"
        )["description"]
        sleep_description = genres.build_genre_detail(
            self.data, "sleep"
        )["description"]

        self.assertIn("能量感突出", party_description)
        self.assertIn("舞蹈性较强", party_description)
        self.assertIn("平均节奏较快", party_description)
        self.assertIn("整体较舒缓", sleep_description)
        self.assertIn("原声元素较突出", sleep_description)
        self.assertIn("平均节奏较慢", sleep_description)

    def test_track_limits_must_be_positive_integers(self):
        with self.assertRaisesRegex(TypeError, "必须是整数"):
            genres.get_popular_tracks(self.data, "rock", top_n=1.5)
        with self.assertRaisesRegex(ValueError, "大于等于 1"):
            genres.get_typical_tracks(self.data, "rock", top_n=0)

    def test_unknown_genre_and_missing_columns_raise_clear_errors(self):
        with self.assertRaisesRegex(ValueError, "没有找到标签"):
            genres.build_genre_detail(self.data, "missing")
        with self.assertRaisesRegex(ValueError, "缺少字段"):
            genres.build_genre_detail(
                self.data.drop(columns="track_name"), "rock"
            )


if __name__ == "__main__":
    unittest.main()
