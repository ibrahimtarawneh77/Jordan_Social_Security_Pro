"""Tests for the bilingual model evaluation and the offline application builder."""

import json
import re
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from analysis import prepare
from build_dashboard import build
from data_generation import generate_data
from sentiment import datasets, experiment, metrics, normalize, predict


class EvaluationTests(unittest.TestCase):
    def test_test_sets_are_balanced_and_disjoint(self):
        examples = datasets()
        for lang in ["en", "ar"]:
            train = {normalize(t) for t, _ in examples[lang, "train"]}
            test = {normalize(t) for t, _ in examples[lang, "test"]}
            self.assertEqual(len(train), 45 if lang == "en" else 72)
            self.assertEqual(len(test), 36)
            self.assertFalse(train & test)
            self.assertEqual(set(Counter(y for _, y in examples[lang, "test"]).values()), {12})

    def test_arabic_normalization(self):
        self.assertEqual(normalize("أَهْــلاً! يا أُردن"), "اهلا يا اردن")
        self.assertEqual(normalize("الموقع مِش شغّال"), "الموقع مش شغال")

    def test_reports_and_held_out_vocabulary(self):
        models, results, details = experiment()
        self.assertEqual(len(details), 180)
        for lang in ["ar", "en"]:
            for key, stats in results[lang]["scores"].items():
                part = [
                    (d["reference"], d["prediction"])
                    for d in details
                    if d["language"] == lang and d["model"] == key
                ]
                self.assertEqual(stats, metrics(part))
                self.assertEqual(stats["n"], 36)
                self.assertTrue(0 <= stats["macro_f1"] <= 1)
        self.assertNotIn("w:rent", models["en"]["NB"]["weights"])
        for model in models["ar"].values():
            self.assertEqual(predict(model, "الموقع مش شغال"), "negative")
            self.assertEqual(predict(model, "الخدمة ممتازة"), "positive")
            self.assertEqual(predict(model, "والله ما قصروا معي"), "positive")
            self.assertEqual(predict(model, ""), "unknown")

    def test_abstention_counts_as_error(self):
        result = metrics(
            [("positive", "positive"), ("negative", "unknown"), ("neutral", "neutral")]
        )
        self.assertEqual(result["unknown"], 1)
        self.assertAlmostEqual(result["accuracy"], 2 / 3)
        self.assertAlmostEqual(result["macro_f1"], 2 / 3)

    def test_offline_bundle(self):
        df = prepare(generate_data())
        with TemporaryDirectory() as directory:
            output = Path(directory)
            _, corr = build(df, output)
            self.assertAlmostEqual(corr.loc["age", "engagement_score"], -0.00440032, 7)
            page = (output / "START.html").read_text(encoding="utf-8")
            payload = json.loads(re.search('id="dataset">(.*?)</script>', page, re.DOTALL)[1])
            self.assertEqual(len(payload["rows"]), 1100)
            self.assertEqual(len(payload["geometry"]), 12)
            self.assertEqual(set(payload["geometry"]) - set(df.governorate), {"Ma'an", "Balqa"})
            self.assertNotIn("/* SCRIPT */", page)
            self.assertNotIn("/* STYLE */", page)
            self.assertNotIn("<script src=", page)


if __name__ == "__main__":
    unittest.main()
