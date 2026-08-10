import unittest

import pandas as pd

import app_helpers as helpers


def make_tracks():
    return pd.DataFrame(
        {
            "track_id": ["first", "second"],
            "track_name": ["Same Song", "Same Song"],
            "artists": ["Artist One", "Artist Two"],
            "album_name": ["Album One", "Album Two"],
            "track_genre": [("rock", "indie"), ("pop",)],
            "popularity": [70, 80],
        }
    )


class AppRecommendationHelperTests(unittest.TestCase):
    def setUp(self):
        self.data = make_tracks()

    def test_format_genres_handles_multiple_and_empty_values(self):
        self.assertEqual(helpers.format_genres(("rock", "indie")), "rock、indie")
        self.assertEqual(helpers.format_genres("pop"), "pop")
        self.assertEqual(helpers.format_genres(None), "")

    def test_tracks_for_ids_preserves_requested_order_and_ignores_missing(self):
        result = helpers.tracks_for_ids(
            self.data,
            ["second", "missing", "first"],
        )

        self.assertEqual(result["track_id"].tolist(), ["second", "first"])

    def test_track_labels_distinguish_same_title_from_different_artists(self):
        labels = helpers.track_option_labels(self.data)

        self.assertNotEqual(labels["first"], labels["second"])
        self.assertIn("Album One", labels["first"])
        self.assertIn("Album Two", labels["second"])

    def test_track_display_uses_chinese_columns_and_keeps_scores(self):
        recommendations = self.data.copy()
        recommendations["匹配度"] = [90.0, 80.0]
        recommendations["音频相似度"] = [85.0, 75.0]
        display = helpers.track_display(recommendations)

        self.assertEqual(
            display.columns.tolist(),
            [
                "歌名",
                "歌手",
                "专辑",
                "标签",
                "流行度",
                "匹配度",
                "音频相似度",
                "歌曲 ID",
            ],
        )
        self.assertEqual(display.loc[0, "标签"], "rock、indie")


if __name__ == "__main__":
    unittest.main()
