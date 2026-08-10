import unittest

import pandas as pd

from views.track_search import (
    build_audio_feature_display,
    build_track_summary,
    format_duration,
    format_key_and_mode,
)


def make_track() -> pd.Series:
    return pd.Series(
        {
            "track_id": "track-1",
            "track_name": "Example Song",
            "artists": "Example Artist",
            "album_name": "Example Album",
            "track_genre": ("pop", "dance"),
            "popularity": 82,
            "duration_ms": 215_000,
            "key": 9,
            "mode": 1,
            "mode_name": "大调",
            "tempo": 120.5,
            "explicit": False,
            "danceability": 0.8,
            "energy": 0.7,
            "valence": 0.6,
            "acousticness": 0.2,
            "instrumentalness": 0.1,
            "liveness": 0.3,
            "speechiness": 0.05,
        }
    )


class TrackSearchViewTests(unittest.TestCase):
    def setUp(self):
        self.track = make_track()

    def test_track_summary_uses_identity_genres_and_audio_character(self):
        summary = build_track_summary(self.track)

        self.assertIn("Example Song", summary)
        self.assertIn("Example Artist", summary)
        self.assertIn("Example Album", summary)
        self.assertIn("pop、dance", summary)
        self.assertIn("能量较高", summary)
        self.assertIn("舞蹈性较高", summary)

    def test_duration_and_key_are_formatted_for_display(self):
        self.assertEqual(format_duration(self.track), "3:35")
        self.assertEqual(format_key_and_mode(self.track), "A 大调")

    def test_audio_feature_display_scales_values_to_percent(self):
        display = build_audio_feature_display(self.track)

        self.assertEqual(
            display.columns.tolist(),
            ["音频特征", "特征值", "含义"],
        )
        danceability = display.loc[
            display["音频特征"].eq("舞蹈性"), "特征值"
        ].iloc[0]
        self.assertEqual(danceability, 80.0)
        self.assertEqual(len(display), 7)


if __name__ == "__main__":
    unittest.main()
