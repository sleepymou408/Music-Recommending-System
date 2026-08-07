import unittest

import pandas as pd

import data_preprocessor as dp
import genre_service as gs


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


if __name__ == "__main__":
    unittest.main()
