import unittest

import app
from app_config import MENU_ITEMS
from views import (
    render_about,
    render_analytics,
    render_genre_explorer,
    render_home,
    render_recommendation,
    render_track_search,
)


class AppStructureTests(unittest.TestCase):
    def test_every_menu_has_one_page_renderer(self):
        self.assertEqual(tuple(app.PAGE_RENDERERS), MENU_ITEMS)
        self.assertEqual(len(set(app.PAGE_RENDERERS.values())), len(MENU_ITEMS))

    def test_page_router_uses_view_modules(self):
        expected = (
            render_home,
            render_track_search,
            render_genre_explorer,
            render_recommendation,
            render_analytics,
            render_about,
        )
        self.assertEqual(tuple(app.PAGE_RENDERERS.values()), expected)


if __name__ == "__main__":
    unittest.main()
