import unittest

import pandas as pd

import search_service as search


def make_search_data():
    return pd.DataFrame(
        {
            "track_id": ["exact-id", "prefix-id", "artist-id"],
            "track_name": ["Love", "Love Again", "Another Song"],
            "artists": ["Love Machine", "Artist Two", "Love Singer"],
            "album_name": ["Album"] * 3,
            "track_genre": [("pop",), ("pop",), ("rock",)],
            "popularity": pd.Series([50, 90, 70], dtype="Int64"),
        }
    )


class SearchServiceTests(unittest.TestCase):
    def setUp(self):
        self.data = make_search_data()

    def test_search_prefers_exact_id(self):
        result = search.search(self.data, "prefix-id")

        self.assertEqual(result["track_id"].tolist(), ["prefix-id"])
        self.assertEqual(result.loc[0, "匹配方式"], "ID")

    def test_search_orders_and_deduplicates_text_matches(self):
        result = search.search(self.data, "love", top_n=10)

        self.assertTrue(result["track_id"].is_unique)
        self.assertEqual(
            result["track_id"].tolist(),
            ["exact-id", "prefix-id", "artist-id"],
        )
        self.assertEqual(
            result["匹配方式"].tolist(),
            ["歌名-精确", "歌名-开头", "歌手"],
        )

    def test_empty_query_returns_empty_result(self):
        result = search.search(self.data, "   ")

        self.assertTrue(result.empty)
        self.assertIn("匹配方式", result.columns)

    def test_search_rejects_non_integer_limit(self):
        with self.assertRaisesRegex(TypeError, "必须是整数"):
            search.search(self.data, "love", top_n=2.5)


if __name__ == "__main__":
    unittest.main()
