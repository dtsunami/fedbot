import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from taxkit.calc import evaluate
from taxkit.items import HELD_OUT_TOPIC, check, make_items, synthetic_table, wash_sale


class FixedDays:
    """Random source that forces one repurchase delay."""

    def __init__(self, days):
        self.days = days

    def randrange(self, start, *_):
        return start

    def choice(self, _):
        return self.days


class ItemsTest(unittest.TestCase):
    def setUp(self):
        self.train, self.test = make_items("train", 30, 1), make_items("test", 30, 1)

    def test_splits_share_no_template_or_question(self):
        for key in ("template", "question", "id"):
            self.assertFalse({i[key] for i in self.train} & {i[key] for i in self.test}, key)
        self.assertNotIn(HELD_OUT_TOPIC, {i["topic"] for i in self.train})
        self.assertIn(HELD_OUT_TOPIC, {i["topic"] for i in self.test})

    def test_reference_answers_pass_under_two_tables(self):
        items = self.train + self.test
        index = {c for i in items for c in (*i["required_citations"], *i["allowed_citations"])}
        self.assertEqual(check(items, [synthetic_table(1), synthetic_table(2)], index), [])
        self.assertTrue(check(items[:1], [synthetic_table(1)], set()))

    def test_generation_is_repeatable(self):
        self.assertEqual(self.test, make_items("test", 30, 1))

    def test_wash_sale_window_ends_after_30_days(self):
        def disallowed(days):
            return evaluate(wash_sale(FixedDays(days))["steps"], synthetic_table(1))["ws"]["disallowed"]

        self.assertGreater(disallowed(30), 0)
        self.assertEqual(disallowed(31), 0)


if __name__ == "__main__":
    unittest.main()