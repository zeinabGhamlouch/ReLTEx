import math
from pathlib import Path
import sys
import unittest

BASELINES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINES))

from evaluate import DATASETS, DAG, METRICS, METHODS, ROUNDS, aggregate, normalize_pairs, read, score


class HarmonizedEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.dag = DAG(["root", "a", "b", "x", "y"],
                       [("root", "a"), ("root", "b"), ("a", "x"), ("b", "x"),
                        ("b", "y"), ("root", "y")])

    def test_multiple_parents_and_longest_paths(self):
        self.assertEqual(self.dag.ancestors["x"], {"root", "a", "b", "x"})
        self.assertEqual(self.dag.depth["y"], 3)
        self.assertEqual(self.dag.similarity("x", "y"), 2 / 3)
        summary, _ = score(self.dag, [{"term": "gold", "gold_parent": "y"}],
                           [("a", "gold"), ("x", "gold")], 1, self.empty)
        self.assertEqual(summary["wu_palmer_overall"], 2 / 3)

    def test_empty_local_candidates(self):
        metrics, detail = score(self.dag, [{"term": "gold", "gold_parent": "b"}],
                                [("a", "gold")], 1, self.empty)
        self.assertIsNone(detail[0]["soft_best_cosine"])
        self.assertEqual(metrics["soft_recall"], 0)
        self.assertEqual(metrics["wu_palmer_overall"], 0.5)

    def test_missing_exact_concept_with_local_soft_hit(self):
        metrics, _ = score(self.dag, [{"term": "gold", "gold_parent": "b"}],
                           [("b", "alias")], 1, lambda child, local, index: (local[0], 0.85))
        self.assertEqual(metrics["exact_local_relation_recall"], 0)
        self.assertEqual(metrics["soft_recall"], 1)
        self.assertEqual(metrics["wu_palmer_overall"], 0)

    def test_duplicate_normalized_placements_and_seed_exclusion(self):
        self.assertEqual(normalize_pairs([(" A ", " Gold "), ("a", "gold"), ("a", " B "),
                                          ("b", "GOLD")], self.dag.depth), {("a", "gold"), ("b", "gold")})

    def test_environment_spelling_regression(self):
        bundle = BASELINES / "local"
        if not bundle.is_dir():
            self.skipTest("Local frozen evaluation historical fixture is unavailable")
        evidence = read(bundle / "visible/environment-round4-spelling.json")
        self.assertEqual((evidence["round"], evidence["record"]), ("round4", 58))
        self.assertEqual(evidence["historical_accepted_list"], "Exploitation of seas")
        self.assertEqual(evidence["accepted_occurrence"], "Exploitation of the seas")
        pair = [evidence["parent"].strip().lower(), "exploitation of the seas"]
        self.assertIn(pair, read(bundle / "predictions/environment.json")["round4"]["ReLTEx"])

    def test_undefined_found_only(self):
        metrics, _ = score(self.dag, [{"term": "gold", "gold_parent": "b"}], [], 1, self.empty)
        self.assertIsNone(metrics["wu_palmer_found"])
        self.assertEqual(metrics["wu_palmer_overall"], 0)

    def test_fixed_denominator(self):
        gold = [{"term": "gold", "gold_parent": "b"}, {"term": "other", "gold_parent": "a"}]
        metrics, _ = score(self.dag, gold, [("b", "gold")], 2, lambda child, local, index: (child, 1.0))
        self.assertEqual(tuple(metrics[k] for k in METRICS[:3]), (0.5, 0.5, 0.5))
        with self.assertRaisesRegex(ValueError, "denominator"):
            score(self.dag, gold[:1], [], 2, self.empty)

    def test_six_round_sample_sd_and_duplicate_rejection(self):
        samples = [0, 0, 0, 1, 1, 1]
        records = [{"dataset": dataset, "method": method, "pool": run,
                    **dict.fromkeys(METRICS, value)} for dataset in DATASETS.values()
                   for method in METHODS for run, value in zip(ROUNDS, samples)]
        total = aggregate(records)[0]
        self.assertEqual(total["soft_recall_mean"], 50)
        self.assertAlmostEqual(total["soft_recall_sample_sd"], 100 * math.sqrt(0.3))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            aggregate(records + records[:1])
        with self.assertRaisesRegex(ValueError, "six-round"):
            aggregate(records[:-1])

    @staticmethod
    def empty(*args):
        raise AssertionError("Encoder called on an empty candidate set")


if __name__ == "__main__":
    unittest.main()
