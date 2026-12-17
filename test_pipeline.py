"""Tests for the Frontrunner pipeline. No network: every fetch is faked."""

import unittest
from datetime import datetime, timezone

import numpy as np

import pipeline


def story(oid, title, hours_ago=0, points=0, author="someone", url="https://example.com/a",
          now=None):
    now = now or datetime(2026, 12, 17, 12, tzinfo=timezone.utc)
    created = now.timestamp() - hours_ago * 3600
    return {
        "objectID": str(oid),
        "title": title,
        "author": author,
        "url": url,
        "points": points,
        "num_comments": 0,
        "created_at": datetime.fromtimestamp(created, tz=timezone.utc).isoformat().replace("+00:00", "Z"),
        "created_at_i": int(created),
    }


class FeatureTests(unittest.TestCase):
    def test_domain_strips_www_and_handles_text_posts(self):
        self.assertEqual(pipeline.domain_of({"url": "https://www.example.com/x"}), "example.com")
        self.assertEqual(pipeline.domain_of({"url": "https://github.com/a/b"}), "github.com")
        self.assertEqual(pipeline.domain_of({"url": ""}), "news.ycombinator.com")

    def test_title_features_read_the_title(self):
        features = pipeline.title_features("Show HN: A tool (2026)")
        self.assertEqual(features["is_show"], 1)
        self.assertEqual(features["has_number"], 1)
        self.assertEqual(features["word_count"], 5)
        self.assertEqual(pipeline.title_features("Ask HN: why?")["is_ask"], 1)

    def test_time_features_are_bounded_and_cyclic(self):
        features = pipeline.time_features(1766000000)
        for key in ("hour_sin", "hour_cos", "dow_sin", "dow_cos"):
            self.assertGreaterEqual(features[key], -1.0)
            self.assertLessEqual(features[key], 1.0)


class LabelTests(unittest.TestCase):
    def test_hit_threshold(self):
        self.assertEqual(pipeline.is_hit({"points": 100}), 1)
        self.assertEqual(pipeline.is_hit({"points": 99}), 0)
        self.assertEqual(pipeline.is_hit({"points": None}), 0)


class HistoryTests(unittest.TestCase):
    def test_author_rate_is_shrunk_towards_the_global_rate(self):
        train = [story(1, "one", points=200, author="star"),
                 story(2, "two", points=5, author="nobody"),
                 story(3, "three", points=3, author="nobody"),
                 story(4, "four", points=1, author="nobody")]
        builder = pipeline.FeatureBuilder().fit_metadata(train)
        star_count, star_rate = builder.author_stats["star"]
        nobody_count, nobody_rate = builder.author_stats["nobody"]
        self.assertEqual(star_count, 1)
        self.assertEqual(nobody_count, 3)
        # one hit out of one is pulled down by the prior, three misses pulled up
        self.assertLess(star_rate, 1.0)
        self.assertGreater(nobody_rate, 0.0)
        self.assertGreater(star_rate, nobody_rate)

    def test_unknown_author_falls_back_to_the_global_rate(self):
        train = [story(1, "one", points=200, author="star"), story(2, "two", points=1, author="x")]
        builder = pipeline.FeatureBuilder().fit_metadata(train)
        self.assertAlmostEqual(builder.author_stats.get("never-seen", (0, builder.global_rate))[1],
                               builder.global_rate)


class SplitTests(unittest.TestCase):
    def test_split_is_strictly_by_time(self):
        stories = [story(i, f"story {i}", hours_ago=100 - i) for i in range(50)]
        train, test = pipeline.split_by_time(stories, test_fraction=0.2)
        self.assertEqual(len(test), 10)
        self.assertLess(max(s["created_at_i"] for s in train),
                        min(s["created_at_i"] for s in test))

    def test_windows_do_not_overlap(self):
        now = datetime(2026, 12, 17, tzinfo=timezone.utc)
        spans = pipeline.windows(now, 95, 60)
        self.assertGreater(len(spans), 10)
        for (start, end), (next_start, _) in zip(spans, spans[1:]):
            self.assertLess(start, end)
            self.assertLessEqual(end, next_start)


class CalibrationTests(unittest.TestCase):
    def test_table_bins_cover_every_row(self):
        truth = np.array([0, 0, 1, 0, 1, 0, 0, 1])
        probabilities = np.array([0.01, 0.02, 0.2, 0.3, 0.4, 0.5, 0.6, 0.9])
        table = pipeline.calibration_table(truth, probabilities, bins=4)
        self.assertEqual(sum(row["n"] for row in table), len(truth))
        self.assertLess(table[0]["predicted"], table[-1]["predicted"])

    def test_perfect_predictions_calibrate_to_themselves(self):
        truth = np.array([0, 0, 1, 1])
        probabilities = np.array([0.0, 0.0, 1.0, 1.0])
        table = pipeline.calibration_table(truth, probabilities, bins=2)
        self.assertEqual(table[0]["observed"], 0.0)
        self.assertEqual(table[-1]["observed"], 1.0)


class ModelTests(unittest.TestCase):
    def test_training_separates_a_planted_signal(self):
        now = datetime(2026, 12, 17, tzinfo=timezone.utc)
        good = [story(i, "Show HN: rust rewrite of a database engine", hours_ago=200 + i,
                      points=180, author="star", url="https://github.com/x") for i in range(60)]
        bad = [story(1000 + i, "Ask HN: how do I learn knitting", hours_ago=300 + i,
                     points=2, author="newbie", url="") for i in range(60)]
        builder, model, y_test, probabilities = pipeline.train(good + bad, good + bad)
        self.assertEqual(len(probabilities), 120)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probabilities))
        self.assertGreater(probabilities[:60].mean(), probabilities[60:].mean())

    def test_scoring_sorts_by_probability_and_keeps_links(self):
        now = datetime(2026, 12, 17, tzinfo=timezone.utc)
        train = [story(i, "Show HN: rust database engine", hours_ago=200 + i, points=150,
                       author="star", url="https://github.com/x") for i in range(30)]
        train += [story(100 + i, "Ask HN: knitting", hours_ago=300 + i, points=1,
                        author="newbie", url="") for i in range(30)]
        builder = pipeline.FeatureBuilder().fit_metadata(train)
        builder.transform(train, fit_text=True)
        model = __import__("sklearn.linear_model", fromlist=["LogisticRegression"]).LogisticRegression(max_iter=500)
        model.fit(builder.transform(train), np.array([pipeline.is_hit(s) for s in train]))
        live = [story(500, "Ask HN: knitting", hours_ago=1, points=0, author="newbie", url=""),
                story(501, "Show HN: rust database engine", hours_ago=1, points=0, author="star",
                      url="https://github.com/x")]
        scored = pipeline.score_stories(builder, model, live)
        self.assertEqual(len(scored), 2)
        self.assertGreaterEqual(scored[0]["probability"], scored[1]["probability"])
        self.assertTrue(scored[0]["discussion"].startswith("https://news.ycombinator.com/item?id="))
        self.assertTrue(all("id" in item and "probability" in item for item in scored))


if __name__ == "__main__":
    unittest.main(verbosity=2)
