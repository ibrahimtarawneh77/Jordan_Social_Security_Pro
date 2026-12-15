"""Run with python -m unittest -v from the project directory."""

import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from docx import Document
from openpyxl import load_workbook

from analysis import clean_text, comparison, label_from_score, prepare, time_counts
from data_generation import REACTIONS, generate_data
from preprocessing_visualization import run


class SampleTests(unittest.TestCase):
    def test_generator_is_reproducible_and_local(self):
        state = random.getstate()
        data = generate_data(20)
        self.assertEqual(random.getstate(), state)
        pd.testing.assert_frame_equal(data, generate_data(20))
        self.assertFalse(data.equals(generate_data(20, seed=19)))
        with self.assertRaisesRegex(ValueError, "positive"):
            generate_data(0)

    def test_default_sample(self):
        data = generate_data()
        self.assertEqual(data.shape, (1100, 24))
        clean = prepare(data)
        self.assertEqual(clean.shape, (1100, 33))
        self.assertEqual(clean.comment_text.nunique(), 45)
        self.assertEqual(
            clean.sentiment_label.value_counts().to_dict(),
            {"positive": 439, "negative": 373, "neutral": 288},
        )
        self.assertEqual(clean.engagement_score.sum(), 156771)
        self.assertEqual(clean.label_match.sum(), 584)
        self.assertEqual(time_counts(clean).shape, (48, 3))
        self.assertEqual(time_counts(clean, True).sum().sum(), 1100)

    def test_duplicate_policy(self):
        data = generate_data(3)
        duplicate = pd.concat([data, data.iloc[[0]]], ignore_index=True)
        self.assertEqual(len(prepare(duplicate)), 3)
        duplicate.loc[3, "likes"] += 1
        with self.assertRaisesRegex(ValueError, "record_id"):
            prepare(duplicate)

    def test_bad_values_include_field_and_row(self):
        cases = {
            "timestamp": "2025-02-30 00:00:00",
            "comment_text": "   ",
            "sector": "Unknown",
            "sentiment_label": "maybe",
            "age": 16,
            "years_of_service": 60,
            "reaction_love": -1,
            "monthly_contrib_jod": 10000,
            "monthly_salary_jod": float("inf"),
            "likes": 2.5,
            "record_id": 0,
        }
        for key, value in cases.items():
            with self.subTest(key=key):
                data = generate_data(2).astype(object)
                data.loc[0, key] = value
                with self.assertRaisesRegex(ValueError, key + r".*2"):
                    prepare(data)

    def test_empty_or_incomplete_input(self):
        with self.assertRaisesRegex(ValueError, "No data"):
            prepare(pd.DataFrame())
        with self.assertRaisesRegex(ValueError, "likes"):
            prepare(generate_data(2).drop(columns="likes"))

    def test_recalculated_fields_and_boundaries(self):
        data = generate_data(4)
        data["hour_of_day"] = data["comment_length"] = data["engagement_score"] = 999
        data["likes"] = [74, 75, 149, 150]
        data[list(REACTIONS)] = 0
        data["age"] = [29, 30, 40, 50]
        data["years_of_service"] = 1
        clean = prepare(data)
        self.assertEqual(clean.engagement_tier.tolist(), ["Low", "Medium", "Medium", "High"])
        self.assertEqual(clean.age_group.tolist(), ["Under 30", "30-39", "40-49", "50+"])
        self.assertTrue((clean.hour_of_day == clean.timestamp.dt.hour).all())
        self.assertTrue((clean.comment_length == clean.comment_text.str.split().str.len()).all())
        self.assertEqual(data.hour_of_day.iloc[0], 999)

    def test_text_cleaning_and_scores(self):
        self.assertEqual(
            clean_text("Don't trust @acct www.site.com self-employed!"),
            "do not trust self employed",
        )
        self.assertEqual(
            [label_from_score(s) for s in (-0.051, -0.05, 0.05, 0.051)],
            ["negative", "neutral", "neutral", "positive"],
        )

    def test_absent_groups_and_months(self):
        data = generate_data(2)
        data["sentiment_label"] = "neutral"
        data["timestamp"] = ["2024-01-01 01:00:00", "2024-03-01 01:00:00"]
        clean = prepare(data)
        self.assertEqual(comparison(clean).shape, (3, 3))
        self.assertEqual(time_counts(clean, True).shape, (24, 3))
        self.assertEqual(time_counts(clean).sum(axis=1).tolist(), [1, 0, 1])

    def test_invalid_input_preserves_previous_results(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            raw = path / "raw.csv"
            generate_data(2).drop(columns="age").to_csv(raw, index=False)
            previous = path / "jordan_ss_cleaned.csv"
            previous.write_text("previous", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "age"):
                run(raw, path)
            self.assertEqual(previous.read_text(encoding="utf-8"), "previous")

    def test_full_pipeline_single_row(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            raw = path / "raw.csv"
            generate_data(1).to_csv(raw, index=False)
            output = path / "result"
            run(raw, output)
            self.assertEqual(len(list((output / "charts").glob("*.png"))), 6)
            self.assertEqual(pd.read_csv(output / "jordan_ss_cleaned.csv").shape, (1, 33))
            report = Document(output / "project_report.docx")
            self.assertFalse(report.core_properties.author)
            self.assertEqual(len(report.inline_shapes), 6)
            book = load_workbook(output / "jordan_ss_cleaned.xlsx")
            self.assertEqual(book["Cleaned Data"].tables["Comments"].ref, "A1:AG2")
            self.assertEqual(book["Summary"]["F8"].data_type, "f")
            book.close()


if __name__ == "__main__":
    unittest.main()
