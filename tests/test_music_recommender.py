import unittest
import warnings

import numpy as np
import pandas as pd

import music_recommender as recommender
import recommender_utils as utils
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

    def test_genre_only_scoring_checks_the_full_candidate_pool(self):
        rows = [
            {
                "track_id": "seed",
                "track_name": "Seed",
                "artists": "Seed Artist",
                "album_name": "Seed Album",
                "track_genre": ("rock",),
                "popularity": 50,
                "energy": 0.0,
            }
        ]
        rows.extend(
            {
                "track_id": f"near-{index}",
                "track_name": f"Near {index}",
                "artists": "Jazz Artist",
                "album_name": "Near Album",
                "track_genre": ("jazz",),
                "popularity": 50,
                "energy": 0.01 + index * 0.001,
            }
            for index in range(50)
        )
        rows.append(
            {
                "track_id": "far-rock",
                "track_name": "Far Rock",
                "artists": "Rock Artist",
                "album_name": "Far Album",
                "track_genre": ("rock",),
                "popularity": 50,
                "energy": 100.0,
            }
        )

        result = recommender.recommend_similar_songs(
            pd.DataFrame(rows),
            "seed",
            top_n=1,
            features=["energy"],
            genre_weight=1.0,
            favorite_weight=0.0,
            chunk_size=7,
        )

        self.assertEqual(result["track_id"].tolist(), ["far-rock"])

    def test_recommendation_keeps_most_popular_cross_album_version(self):
        original = self.data.loc[self.data["track_id"] == "one"].iloc[0]
        another_album = original.copy()
        another_album["track_id"] = "another-album-id"
        another_album["album_name"] = "Another Album"
        another_album["popularity"] = 99
        data = pd.concat(
            [self.data, pd.DataFrame([another_album])],
            ignore_index=True,
        )

        result = recommender.recommend_similar_songs(
            data,
            "seed",
            top_n=len(data),
            features=self.features,
        )

        self.assertIn("another-album-id", result["track_id"].tolist())
        self.assertNotIn("one", result["track_id"].tolist())

    def test_seed_cross_album_versions_are_not_recommended_back(self):
        seed = self.data.loc[self.data["track_id"] == "seed"].iloc[0]
        another_album = seed.copy()
        another_album["track_id"] = "seed-high-version"
        another_album["album_name"] = "Another Album"
        another_album["popularity"] = 99
        data = pd.concat(
            [self.data, pd.DataFrame([another_album])],
            ignore_index=True,
        )

        result = recommender.recommend_similar_songs(
            data,
            "seed",
            top_n=len(data),
            features=self.features,
        )

        self.assertNotIn("seed", result["track_id"].tolist())
        self.assertNotIn("seed-high-version", result["track_id"].tolist())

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

    def test_favorite_excludes_higher_popularity_version_of_same_song(self):
        favorite = self.data.loc[self.data["track_id"] == "one"]
        higher_version = favorite.iloc[0].copy()
        higher_version["track_id"] = "one-high-version"
        higher_version["album_name"] = "Another Album"
        higher_version["popularity"] = 99
        data = pd.concat(
            [self.data, pd.DataFrame([higher_version])],
            ignore_index=True,
        )

        result = recommender.recommend_similar_songs(
            data,
            "seed",
            top_n=len(data),
            features=self.features,
            favorites=favorite,
        )

        self.assertNotIn("one", result["track_id"].tolist())
        self.assertNotIn("one-high-version", result["track_id"].tolist())

    def test_favorites_are_deduplicated_by_track_id(self):
        favorite = self.data.loc[self.data["track_id"] == "four"]
        duplicated = pd.concat([favorite, favorite], ignore_index=True)

        cleaned = utils.coerce_favorites(duplicated, self.features)

        self.assertEqual(cleaned["track_id"].tolist(), ["four"])

    def test_favorites_without_ids_are_not_deduplicated(self):
        favorites = pd.DataFrame(
            {
                "track_id": [pd.NA, pd.NA],
                "energy": [0.51, 0.60],
                "danceability": [0.51, 0.60],
            }
        )

        cleaned = utils.coerce_favorites(favorites, self.features)

        self.assertEqual(len(cleaned), 2)

    def test_favorite_similarity_uses_the_most_similar_top_k(self):
        favorite_rows = pd.DataFrame(
            {
                "energy": [0.51, 0.51, 0.51, 10.0],
                "danceability": [0.51, 0.51, 0.51, 10.0],
            }
        )

        top_three = self.recommend(
            top_n=5,
            favorites=favorite_rows,
            genre_weight=0.0,
            favorite_weight=0.5,
            favorite_top_k=3,
        ).set_index("track_id")
        all_four = self.recommend(
            top_n=5,
            favorites=favorite_rows,
            genre_weight=0.0,
            favorite_weight=0.5,
            favorite_top_k=4,
        ).set_index("track_id")

        self.assertEqual(top_three.loc["one", "喜爱相似度"], 100.0)
        self.assertGreater(
            top_three.loc["one", "喜爱相似度"],
            all_four.loc["one", "喜爱相似度"],
        )

    def test_favorite_without_genre_uses_audio_similarity_only(self):
        favorite = pd.DataFrame(
            {"energy": [0.51], "danceability": [0.51]}
        )

        result = self.recommend(
            top_n=5,
            favorites=favorite,
            genre_weight=0.0,
            favorite_weight=0.5,
        ).set_index("track_id")

        self.assertEqual(result.loc["one", "喜爱相似度"], 100.0)

    def test_recommendation_rejects_non_numeric_favorite_features(self):
        favorite = self.data.loc[self.data["track_id"] == "four"].copy()
        favorite["energy"] = "unknown"

        with self.assertRaisesRegex(ValueError, "喜爱歌曲的推荐特征必须是数值"):
            self.recommend(favorites=favorite)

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

    def test_empty_filtered_result_with_favorites_has_no_warning(self):
        favorite = self.data.loc[self.data["track_id"] == "four"]

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = self.recommend(
                top_n=5,
                favorites=favorite,
                min_popularity=100,
            )

        self.assertTrue(result.empty)
        self.assertIn("喜爱相似度", result.columns)

    def test_missing_seed_genre_reallocates_weight_to_audio(self):
        target = pd.Series(
            {"energy": 0.51, "danceability": 0.51}
        )

        result = self.recommend(
            seed=target,
            top_n=1,
            genre_weight=0.3,
            favorite_weight=0.0,
        )

        self.assertEqual(result.loc[0, "track_id"], "one")
        self.assertEqual(result.loc[0, "匹配度"], 100.0)

    def test_prebuilt_index_returns_the_same_ranking(self):
        index = recommender.build_recommendation_index(
            self.data, self.features
        )

        direct = self.recommend(top_n=4)
        indexed = recommender.recommend_similar_songs(
            index,
            "seed",
            top_n=4,
        )

        self.assertEqual(
            direct["track_id"].tolist(),
            indexed["track_id"].tolist(),
        )

    def test_artist_diversity_limit_is_optional(self):
        data = self.data.copy()
        data.loc[data["track_id"].isin(["one", "two"]), "artists"] = (
            "Shared Artist"
        )

        result = recommender.recommend_similar_songs(
            data,
            "seed",
            top_n=5,
            features=self.features,
            max_tracks_per_artist=1,
        )

        self.assertLessEqual(result["artists"].value_counts().max(), 1)

    def test_legacy_same_title_parameter_is_still_supported(self):
        same_release = self.data.iloc[0].copy()
        same_release["track_id"] = "same-release"
        data = pd.concat(
            [self.data, pd.DataFrame([same_release])],
            ignore_index=True,
        )

        result = recommender.recommend_similar_songs(
            data,
            "seed",
            top_n=len(data),
            features=self.features,
            exclude_same_title=False,
        )

        self.assertIn("same-release", result["track_id"].tolist())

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
