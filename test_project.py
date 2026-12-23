"""Offline checks, including validation of the supplied splits."""
import json
import csv
import os
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
from pathlib import Path

from collect_pairs import pair
from common import read, train_rows
from train import reward
from config import N, BUDGET, GROUP
from common import write_rows, save
import evaluate


class ProjectTests(unittest.TestCase):
    def test_splits(self):
        rows = train_rows()
        self.assertEqual(rows, train_rows())
        self.assertEqual(len(rows), N)
        self.assertEqual(len(rows) * GROUP, BUDGET)
        for name, size in (("train", 7173), ("dev", 300), ("test_inputs", 1319)):
            data = read(f"data/{name}.jsonl")
            self.assertEqual(len(data), size)
            fields = {"id", "question"}
            if name != "test_inputs":
                fields.update(["solution", "answer"])
            self.assertTrue(all(set(r) == fields for r in data))
            if name != "train":
                self.assertTrue({r["id"] for r in rows}.isdisjoint(r["id"] for r in data))

    def test_reward(self):
        texts = ["18", "#### 18.0", "#### 1 #### 18", "#### -$1,200"]
        self.assertEqual(reward(texts, [18, 18, 18, -1200]), [0, 1, 0, 1])
        self.assertEqual(pair(texts, "18"), {"chosen": texts[1], "rejected": texts[0]})
        self.assertIsNone(pair(texts, "5"))
        self.assertIsNone(pair(["#### 5"] * 4, "5"))

    def test_notebook(self):
        nb = json.loads(Path("hw4.ipynb").read_text(encoding="utf-8"))
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), cell["id"], "exec")

    def test_summary(self):
        source = read("data/dev.jsonl")[:5]
        original = Path.cwd()
        with TemporaryDirectory() as tmp, patch.object(evaluate, "plot"), patch("builtins.print"):
            self.addCleanup(os.chdir, original)
            os.chdir(tmp)
            try:
                write_rows("data/dev.jsonl", source)
                write_rows("data/test_inputs.jsonl", [dict(id="test", question="Example")])
                save("runs/collection.json", json.dumps(dict(generations=BUDGET)))
                for name in ("base", "dpo", "dpo_ablation", "grpo"):
                    save(f"runs/dev_{name}.json", json.dumps(dict(mean_answer_tokens=3)))
                    save(f"runs/{name}.json", json.dumps(dict(generations=BUDGET, train_minutes=1)))
                    predictions = []
                    for row in source:
                        answer = None if name == "base" else row["answer"]
                        text = "missing" if answer is None else "#### " + answer
                        predictions.append(dict(id=row["id"], text=text, answer=answer))
                    write_rows(f"runs/dev_answers_{name}.jsonl", predictions)
                evaluate.main()
                with open("experiments.csv", encoding="utf-8") as f:
                    results = list(csv.DictReader(f))
                self.assertEqual([float(r["dev_accuracy"]) for r in results], [0, 1, 1, 1])
                self.assertEqual(evaluate.stats("diagnostics")["grpo"]["bare_correct"], 5)
                self.assertEqual(len(evaluate.stats("review")), 5)
            finally:
                os.chdir(original)


if __name__ == "__main__":
    unittest.main()
