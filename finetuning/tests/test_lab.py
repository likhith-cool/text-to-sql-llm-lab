import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from finetune_lab.benchmark import export_bird, replay, report, score_predictions
from finetune_lab.config import EXPERIMENTS, Settings, training_order
from finetune_lab.data import Data, prepare
from finetune_lab.io import read_json, write_jsonl
from finetune_lab.tasks import text2sql
from finetune_lab.training import build_examples, ensure_left_padded_rollouts


class SQLTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.db = self.root / "sample.sqlite"
        with closing(sqlite3.connect(self.db)) as database, database:
            database.execute("CREATE TABLE items (name TEXT)")
            database.executemany("INSERT INTO items VALUES (?)", [("B",), ("A",), ("A",)])

    def score(self, gold, prediction):
        row = {"query": gold, "databases": [self.db.name]}
        return text2sql.score(row, prediction, self.root)

    def test_unordered_and_ordered_results_preserve_duplicates(self):
        result = self.score("SELECT name FROM items", "SELECT name FROM items ORDER BY name")
        self.assertTrue(result["execution_accuracy"])
        self.assertFalse(self.score("SELECT name FROM items", "SELECT DISTINCT name FROM items")["execution_accuracy"])
        self.assertFalse(self.score("SELECT name FROM items ORDER BY name", "SELECT name FROM items ORDER BY name DESC")[
            "execution_accuracy"
        ])

    def test_exact_match_keeps_string_case_and_unwraps_fences(self):
        self.assertFalse(self.score("SELECT 'Alice'", "select 'alice'")["normalized_exact_match"])
        fence = chr(96) * 3
        result = self.score("SELECT name FROM items", f"{fence}sql\nSELECT name FROM items; -- note\n{fence}")
        self.assertTrue(result["normalized_exact_match"])
        self.assertTrue(result["execution_accuracy"])

    def test_query_authorizer_rejects_writes_and_multiple_statements(self):
        for query in (
            "DELETE FROM items",
            "WITH names AS (SELECT 'A') DELETE FROM items;",
            "SELECT name FROM items; DELETE FROM items",
            "SELECT load_extension('unused')",
        ):
            self.assertFalse(text2sql.is_read_query(self.db, query), query)
            self.assertFalse(self.score("SELECT name FROM items", query)["execution_success_rate"], query)
        self.assertEqual(text2sql.execute(self.db, "SELECT COUNT(*) FROM items"), [(3,)])

    def test_bird_jsonl_export_preserves_release_order_and_all_rows(self):
        db_root = self.root / "bird"
        db_path = db_root / "sample" / "sample.sqlite"
        db_path.parent.mkdir(parents=True)
        db_path.write_bytes(self.db.read_bytes())
        release = self.root / "mini_dev_sqlite.jsonl"
        write_jsonl(release, [
            {"question_id": 8, "db_id": "sample", "question": "List names", "SQL": "SELECT name FROM items",
             "evidence": "Use the name column."},
            {"question_id": 9, "db_id": "sample", "question": "Count names", "SQL": "SELECT COUNT(*) FROM items"},
        ])
        prepared = self.root / "prepared"
        prepare("text2sql", "bird", prepared, release, db_root)
        data = Data.open(prepared, "text2sql")
        self.assertIn("Evidence: Use the name column.", text2sql.prompt(data.split("test")[0])[-1]["content"])
        predictions = self.root / "predictions.jsonl"
        write_jsonl(predictions, [{"id": "bird-1", "prediction": "DELETE FROM items"},
                                  {"id": "bird-0", "prediction": "select name from items"}])
        output = self.root / "official.json"
        self.assertEqual(export_bird(data, predictions, output), 2)
        self.assertEqual(list(read_json(output).items()), [
            ("0", "select name from items\t----- bird -----\tsample"),
            ("1", "INVALID_SQL\t----- bird -----\tsample"),
        ])
        write_jsonl(predictions, [{"id": "bird-0", "prediction": "select name from items"}])
        with self.assertRaisesRegex(ValueError, "one prediction per BIRD row"):
            export_bird(data, predictions, self.root / "partial.json")


class StubTokenizer:
    eos_token = "<eos>"

    def apply_chat_template(self, messages, **kwargs):
        return self(" ".join(message["content"] for message in messages))

    def __call__(self, text, **kwargs):
        return {"input_ids": text.split()}


class RecipeTests(unittest.TestCase):
    def test_rollout_tokenizer_honors_left_padding_and_restores_training_state(self):
        class RolloutTokenizer:
            padding_side = "right"

            def apply_chat_template(self, messages, **kwargs):
                # Simulate the installed tokenizer ignoring the call's padding argument.
                return self.padding_side

        tokenizer = RolloutTokenizer()
        ensure_left_padded_rollouts(tokenizer)
        self.assertEqual(tokenizer.apply_chat_template([], padding_side="left"), "left")
        self.assertEqual(tokenizer.padding_side, "right")
        self.assertEqual(tokenizer.apply_chat_template([], padding_side="right"), "right")

    def test_teaching_recipes_build_sql_training_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "text2sql"
            prepare("text2sql", "synthetic", root, None, None)
            data = Data.open(root, "text2sql")
            settings = Settings.load("text2sql", "smoke")
            rows = data.split("train", 8)
            for objective in {experiment.objective for experiment in EXPERIMENTS.values()} - {"baseline"}:
                with self.subTest(objective=objective):
                    samples, references, dropped = build_examples(settings, objective, rows, data, StubTokenizer(), 42)
                    self.assertEqual(sum(dropped.values()), 0)
                    self.assertEqual(len(samples), 16 if objective == "kto" else 8)
                    if objective in {"grpo", "dapo", "gspo"}:
                        self.assertEqual(set(samples[0]), {"prompt", "example_id"})
                        self.assertEqual(set(references), {row["id"] for row in rows})
                    if objective in {"dpo", "orpo"}:
                        self.assertNotEqual(samples[0]["chosen"], samples[0]["rejected"])
            self.assertEqual(training_order(["grpo", "dpo", "cpt-sft"]),
                             ["sft-qlora", "grpo", "dpo", "cpt-qlora", "cpt-sft"])

    def test_replay_generates_comparable_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepare("text2sql", "synthetic", root / "data", None, None)
            data = Data.open(root / "data", "text2sql")
            config = Settings.load("text2sql", "smoke")
            good = replay(config, data, "gold", root / "gold")
            mixed = replay(config, data, "mixed", root / "mixed", mock=True)
            self.assertEqual(good["benchmark_id"], mixed["benchmark_id"])
            self.assertEqual(good["execution_accuracy"], 1)
            self.assertAlmostEqual(mixed["execution_accuracy"], 2 / 3, places=6)
            self.assertEqual(report(root, root / "comparison"), 2)
            with self.assertRaisesRegex(ValueError, "Missing"):
                score_predictions("text2sql", data, data.split("test", 2), [])


if __name__ == "__main__":
    unittest.main()
