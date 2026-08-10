import unittest
from unittest.mock import patch

import pandas as pd

import views.about as about


class AboutViewTests(unittest.TestCase):
    @patch.object(about, "st")
    def test_about_page_contains_required_project_information(self, streamlit):
        about.render_about(pd.DataFrame())

        rendered_text = "\n".join(
            str(call.args[0])
            for method in (
                streamlit.title,
                streamlit.write,
                streamlit.subheader,
                streamlit.markdown,
                streamlit.warning,
            )
            for call in method.call_args_list
            if call.args
        )
        required_terms = (
            "Spotify Tracks Dataset",
            "主要字段",
            "缺失",
            "重复",
            "类型",
            "异常",
            "唯一歌曲",
            "四项数据分析",
            "z-score",
            "均方根距离",
            "Jaccard",
            "临时喜爱画像",
            "0.55",
            "0.15",
            "0.30",
            "静态快照",
            "专辑封面",
            "试听地址",
            "登录",
            "持久化收藏",
            "播放历史",
            "README.md",
            "RECOMMENDER_DESIGN.md",
        )

        for term in required_terms:
            with self.subTest(term=term):
                self.assertIn(term, rendered_text)


if __name__ == "__main__":
    unittest.main()
