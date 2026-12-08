import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import pandas as pd
from train_models import load_validate, normalize_text, pipeline_for, score
from predict import writing_statistics

class TestPackage(unittest.TestCase):
    def test_normalize_text(self):
        self.assertEqual(normalize_text("Hello\n \tworld!"), "Hello world!")
    def test_style_statistics(self):
        r = writing_statistics("One small sentence. Another sentence here!")
        self.assertEqual(r["word_count"], 6)
        self.assertEqual(r["sentence_count"], 2)
    def test_demo_classifier_plumbing_only(self):
        # Checks code mechanics on *toy fixtures*, NOT the real model's accuracy.
        texts = [
            "a report about finance markets and investments stocks in the economy " + str(i)
            for i in range(8)
        ] + [
            "the adventure of a traveler in ancient mountains and the wild rivers " + str(i)
            for i in range(8)
        ]
        labels = ["finance"] * 8 + ["travel"] * 8
        for name in ["LogisticRegression", "LinearSVC"]:
            model = pipeline_for(name)
            model.fit(texts, labels)
            self.assertIn(model.predict([texts[0]])[0], labels)
            self.assertEqual(score(model, texts, labels)["samples"], 16)
    def test_missing_real_data(self):
        with TemporaryDirectory() as root:
            with self.assertRaises(FileNotFoundError):
                load_validate(Path(root) / "not-a-real-dataset.csv")

if __name__ == "__main__":
    unittest.main()

class TestInferenceShape(unittest.TestCase):
    def test_inference_contract_with_toy_fixture(self):
        from predict import infer
        import joblib
        with TemporaryDirectory() as directory:
            location = Path(directory)
            text_a = [f"Market and finance discussion: stocks revenue bank funds {i} news." for i in range(10)]
            text_b = [f"Travel and leisure discussion: mountains resort river journeys {i} news." for i in range(10)]
            detector = pipeline_for("LogisticRegression")
            detector.fit(text_a + text_b, ["Human"] * 10 + ["AI"] * 10)
            author_text = (
                [f"Portfolio investment markets finance corporate banks {i} report." for i in range(10)]
                + [f"Ocean waves beaches water island tropical {i} vacation." for i in range(10)]
                + [f"Classical music concert violin orchestra piano {i} showcase." for i in range(10)]
            )
            authors = ["AuthorA"] * 10 + ["AuthorB"] * 10 + ["AuthorC"] * 10
            identifier = pipeline_for("LinearSVC")
            identifier.fit(author_text, authors)
            joblib.dump(detector, location / "ai_detector.joblib")
            joblib.dump(identifier, location / "author_identifier.joblib")
            result = infer("Market and finance discussion: stocks revenue bank funds 0 news.", location)
            self.assertIn(result["writing_type_prediction"], ["Human", "AI"])
            self.assertIn("writing_statistics", result)
            self.assertIn("top_known_authors", result)
