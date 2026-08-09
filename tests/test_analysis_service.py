import unittest

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

import analysis_service as analysis


def make_analysis_data():
    size = 10
    return pd.DataFrame(
        {
            "track_id": [f"track-{index}" for index in range(size)],
            "track_genre": [
                ("rock", "pop"),
                ("rock",),
                ("pop",),
                ("jazz",),
                ("jazz", "study"),
                ("classical",),
                ("classical", "study"),
                ("electronic",),
                ("electronic", "party"),
                ("party",),
            ],
            "popularity": pd.Series(
                [15, 25, 35, 45, 55, 30, 40, 65, 75, 85], dtype="Int64"
            ),
            "explicit": pd.Series(
                [False, False, True, False, True, False, False, True, True, True],
                dtype="boolean",
            ),
            "danceability": np.linspace(0.15, 0.90, size),
            "energy": np.linspace(0.90, 0.20, size),
            "loudness": np.linspace(-22, -4, size),
            "speechiness": np.linspace(0.03, 0.30, size),
            "acousticness": np.linspace(0.95, 0.05, size),
            "instrumentalness": np.linspace(0.80, 0.01, size),
            "liveness": np.linspace(0.10, 0.55, size),
            "valence": np.linspace(0.20, 0.85, size),
            "tempo": np.linspace(70, 170, size),
            "duration_min": np.linspace(2.5, 5.0, size),
        }
    )


class AnalysisServiceTests(unittest.TestCase):
    def setUp(self):
        self.data = make_analysis_data()

    def tearDown(self):
        plt.close("all")

    def test_genre_popularity_returns_ranked_top_n(self):
        result = analysis.analyze_genre_popularity(self.data, top_n=3)

        self.assertEqual(len(result), 3)
        self.assertIn("流行度指数", result.columns)
        self.assertTrue(result["流行度指数"].is_monotonic_decreasing)

    def test_genre_profiles_are_normalized_and_selectable(self):
        profiles = analysis.analyze_genre_feature_profiles(self.data)
        selected = analysis.analyze_genre_feature_profiles(
            self.data, genres=["rock", "classical"]
        )
        representatives = analysis.select_representative_genres(
            profiles, n_genres=3
        )

        self.assertEqual(
            profiles.columns.tolist(),
            ["舞蹈性", "能量", "愉悦度", "原声性", "节奏"],
        )
        self.assertTrue(profiles.ge(0).all().all())
        self.assertTrue(profiles.le(1).all().all())
        self.assertEqual(selected.index.tolist(), ["rock", "classical"])
        self.assertEqual(len(representatives), 3)
        self.assertEqual(len(set(representatives)), 3)

    def test_correlation_and_explicit_analyses_return_structured_results(self):
        factors = analysis.analyze_popularity_factors(self.data)
        explicit = analysis.analyze_explicit_popularity(self.data)

        self.assertEqual(set(factors.index), set(analysis.POPULARITY_FEATURES))
        self.assertTrue(
            {"Spearman相关系数", "Pearson相关系数", "关联方向", "关联强度"}
            <= set(factors.columns)
        )
        self.assertEqual(set(explicit.index), {"显式内容", "非显式内容"})
        self.assertEqual(int(explicit["歌曲数量"].sum()), len(self.data))

    def test_five_plot_functions_return_independent_figures(self):
        popularity = analysis.analyze_genre_popularity(self.data)
        profiles = analysis.analyze_genre_feature_profiles(self.data)
        factors = analysis.analyze_popularity_factors(self.data)
        representatives = analysis.select_representative_genres(profiles, 3)

        figures = [
            analysis.plot_genre_popularity(popularity),
            analysis.plot_genre_radar(
                profiles.loc[representatives[0]], representatives[0]
            ),
            analysis.plot_genre_feature_heatmap(
                profiles.loc[representatives]
            ),
            analysis.plot_popularity_factors(factors),
            analysis.plot_explicit_popularity_boxplot(self.data),
        ]

        self.assertTrue(all(isinstance(figure, Figure) for figure in figures))
        self.assertEqual(len({figure.number for figure in figures}), 5)
        for figure in figures:
            plt.close(figure)
        self.assertEqual(plt.get_fignums(), [])

    def test_analysis_reports_missing_columns_clearly(self):
        with self.assertRaisesRegex(ValueError, "缺少字段"):
            analysis.analyze_popularity_factors(
                self.data.drop(columns="popularity")
            )


if __name__ == "__main__":
    unittest.main()
