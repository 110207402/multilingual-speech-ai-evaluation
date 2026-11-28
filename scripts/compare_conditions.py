"""Compare recognition conditions on the same utterances within each language."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from speech_eval.metrics import character_error_counts


def compare_conditions(records):
    """Aggregate one matched set per language; never substitute a missing prediction."""
    conditions = None
    seen = set()
    edits = defaultdict(int)
    characters = defaultdict(int)
    utterances = defaultdict(int)
    for row in records:
        key = (row["language"], row["id"])
        if key in seen:
            raise ValueError(f"Duplicate utterance: {key}")
        seen.add(key)
        predictions = row["hypotheses"]
        if conditions is None:
            conditions = tuple(predictions)
        if "clean" not in predictions or len(predictions) < 2 or set(predictions) != set(conditions):
            raise ValueError(f"Each utterance needs the same clean and comparison conditions: {key}")
        language = row["language"]
        reference = row["reference"]
        if not reference.strip():
            raise ValueError(f"Missing reference transcript: {key}")
        for name, hypothesis in predictions.items():
            count, length = character_error_counts(reference, hypothesis)
            edits[language, name] += count
        characters[language] += length
        utterances[language] += 1
    if not conditions:
        raise ValueError("No utterances to compare")
    results = []
    for language in sorted(characters):
        length = characters[language]
        baseline = edits[language, "clean"] / length
        for name in conditions:
            count = edits[language, name]
            rate = count / length
            results.append((language, name, utterances[language], count, length, rate, rate - baseline))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSONL with one utterance and all conditions per line")
    args = parser.parse_args()
    with args.input.open(encoding="utf-8") as source:
        rows = compare_conditions(json.loads(line) for line in source if line.strip())
    print(f"{'Language':8} {'Condition':18}  Lines  Edits/Chars      CER   vs clean")
    for language, condition, lines, edits, length, rate, delta in rows:
        print(f"{language:8} {condition:18} {lines:6}   {edits:3}/{length:<4}   {rate:6.1%}  {delta * 100:+6.1f} pp")


if __name__ == "__main__":
    main()
