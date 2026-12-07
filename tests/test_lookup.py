"""Regression checks for title aliases, identity matching and seen-item exclusion."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model import ContentBasedRecommender


class LookupTests(unittest.TestCase):
    def setUp(self):
        self.model = ContentBasedRecommender(mode="tfidf_genres")
        self.catalog = pd.DataFrame({
            "id": [11, 3, 8, 22, 25, 31, 42],
            "title": ["Novel", "Main series", "Other", "Action", "Spin-off", "Last", "Mystery"],
            "title_en": ["Demon Slayer: Novel", "Demon Slayer: Series", "Action",
                         "Action", "", "Last", "Mystery"],
            "media_type": ["light_novel"] + ["manga"] * 6,
            "status": ["finished"] * 7, "genres_tokens": ["action mystery"] * 7,
            "authors_tokens": ["creator"] * 7, "serialization_tokens": ["mag"] * 7,
            "synopsis_clean": ["story"] * 7,
        })
        self.ratings = pd.DataFrame({"user": ["Reader", "Reader", "ABC", "abc"],
                                     "manga_id": [3, 8, 11, 22], "score": [10, 1, 8, 9]})
        self.model.fit(self.catalog, self.ratings)

    def test_alias_precedence(self):
        lookup = self.model.title_lower_to_idx
        self.assertEqual(self.catalog.iloc[lookup["demon slayer"]].id, 3)
        self.assertEqual(self.catalog.iloc[lookup["demon slayer: novel"]].id, 11)
        self.assertEqual(self.catalog.iloc[lookup["action"]].id, 22)
        self.assertNotIn("", lookup)

    def test_case_fold_never_merges_users(self):
        self.assertEqual(self.model.resolve_user(" READER "), "Reader")
        self.assertEqual(self.model.resolve_user("ABC"), "ABC")
        self.assertEqual(self.model.resolve_user("abc"), "abc")
        with self.assertRaises(ValueError):
            self.model.resolve_user("AbC")

    def test_ties_and_small_pools(self):
        def recommended(model, rated_only=False):
            idx, scores = model.recommend_indices_for_user("READER", rated_pool_only=rated_only)
            self.assertTrue(np.isfinite(scores).all())
            return model.manga_df.iloc[idx].id.tolist()

        result = recommended(self.model)
        self.assertEqual(len(result), 5)
        self.assertFalse(set(result).intersection({3, 8}))
        self.assertEqual(set(recommended(self.model, True)), {11, 22})
        self.model.fit(self.catalog.iloc[::-1], self.ratings)
        self.assertEqual(recommended(self.model), result)


if __name__ == "__main__":
    unittest.main()

