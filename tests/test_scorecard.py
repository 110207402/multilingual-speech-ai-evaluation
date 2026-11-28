import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.evaluate import evaluate


class ScorecardTest(unittest.TestCase):
    def test_entity_found_in_wrong_row_does_not_count_as_a_hit(self):
        correct_text_and_role = {"reference": "雨", "hypothesis": "雨",
                                 "reference_role": "agent", "predicted_role": "agent"}
        records = [
            dict(correct_text_and_role, reference_pii=["example"], predicted_pii=[]),
            dict(correct_text_and_role, reference_pii=[], predicted_pii=["example"]),
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in records), encoding="utf-8")
            score = evaluate(path)
        self.assertEqual(score["pii_precision"], 0)
        self.assertEqual(score["pii_recall"], 0)
