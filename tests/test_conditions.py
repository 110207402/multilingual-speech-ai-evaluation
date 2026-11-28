import unittest

from scripts.compare_conditions import compare_conditions


def example(utterance, reference, clean, echo):
    return {"id": utterance, "language": "zh-TW", "reference": reference,
            "hypotheses": {"clean": clean, "echo": echo}}


class PairedConditionsTest(unittest.TestCase):
    def test_reference_length_weighting_and_empty_prediction(self):
        rows = [example("a", "下雨", "下雨", ""), example("b", "今天會下雨嗎", "今天下雨嗎", "今天下雨嗎")]
        clean, echo = compare_conditions(rows)
        self.assertEqual(clean[2:5], (2, 1, 8))
        self.assertEqual(echo[2:5], (2, 3, 8))
        self.assertAlmostEqual(echo[-1], 0.25)

    def test_condition_missing(self):
        a = example("a", "下雨", "下雨", "雨")
        b = example("b", "天晴", "天晴", "天晴")
        del b["hypotheses"]["echo"]
        with self.assertRaisesRegex(ValueError, "same clean and comparison"):
            compare_conditions([a, b])

    def test_repeated_utterance(self):
        row = example("a", "下雨", "下雨", "雨")
        with self.assertRaisesRegex(ValueError, "Duplicate utterance"):
            compare_conditions([row, row])

    def test_separate_languages(self):
        a = example("a", "下雨", "下雨", "雨")
        b = example("a", "落雨", "落雨", "落雨")
        b["language"] = "nan-TW"
        result = compare_conditions([a, b])
        self.assertEqual([(row[0], row[-1]) for row in result if row[1] == "echo"],
                         [("nan-TW", 0.0), ("zh-TW", 0.5)])
