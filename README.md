# Multilingual Speech AI Evaluation

A transcript can contain every word of a call and still put a promise in the wrong speaker’s mouth. This Mandarin and Taiwanese Hokkien speech project evaluates the words, the speaker turns, the roles attached to them, and the personal information that must be detected before sharing a transcript.

> All code and sample data in this repository were rebuilt for public demonstration. The samples are synthetic and contain no employer data, internal endpoints, credentials, recordings, or proprietary source code.

## What I did

I built a prototype that turned Mandarin and Taiwanese Hokkien calls into structured transcripts. I used text-to-speech to replay the same words with background speech or echo, then measured which transcription errors changed.

I ran **4,047 case-level evaluations** across streaming ASR, batch ASR, Hokkien benchmarking, PII detection, and diarization and speaker-role assignment. Each evaluation counts a case tested with a particular model, method or configuration. The approximately 2,800 inferences in the earlier write-up covered the first four workstreams. A single recording can contribute to several evaluations.

## Try the controlled comparison

In the [paired example](examples/paired_transcripts.jsonl), a fictional Mandarin speaker says **圖書館今天不開門** (“the library is closed today”). The hypothetical echo transcript drops just one character, **不** (“not”). The result says the library is open. A single character error can reverse the meaning of a sentence.

The example contains four invented utterances in two languages. Each has a clean transcript prediction and predictions for two noise conditions. These predictions were written for the demo. Running the comparison requires only Python 3.10+ on macOS/Linux.

```sh
PYTHONPATH=src python3 scripts/compare_conditions.py examples/paired_transcripts.jsonl
```

The [comparison code](scripts/compare_conditions.py) scores the same lines in each condition and divides total character edits by total reference characters within each language. On the two Mandarin lines, clean predictions have 0 edits in 16 characters. The echo predictions have 2 in 16 (12.5%). Inspecting the individual lines shows which edit changed the meaning. The four-line demo is separate from the original evaluation below.

## Reported PoC results

| Component | Best aggregate result |
| --- | ---: |
| Mandarin ASR | 6.54% character error rate (CER) |
| Taiwanese Hokkien ASR | 21.78% CER |
| PII detection | 94.8% recall vs. 46.7% for an open-source baseline |
| Speaker diarization | 5.95% diarization error rate (DER) |
| Agent/customer role assignment | 94.6% accuracy across 37 two-person scenarios |

Each row reports the result for its own component and evaluation set. The controlled tests included synthetic speech. Performance on live calls would need separate validation using representative, consented recordings. The public examples below demonstrate how the metrics are calculated.

## Evaluation flow

The diagram shows the scope of the prototype. The public code starts with supplied predictions and aligned duration totals.

```mermaid
flowchart LR
    A["Synthetic multilingual audio"] --> B["ASR adapters"]
    A --> C["Diarization adapters"]
    B --> D["Normalized transcripts"]
    C --> E["Speaker segments"]
    D --> F["PII detection"]
    E --> G["Role assignment"]
    D --> H["CER evaluation"]
    F --> I["Precision / recall / F1"]
    E --> J["DER evaluation"]
    G --> K["Role accuracy"]
    H --> L["Model scorecard"]
    I --> L
    J --> L
    K --> L
    L --> M{"Confidence threshold"}
    M -->|pass| N["Structured output"]
    M -->|review| O["Human validation queue"]
```

## Repository contents

- `src/speech_eval/metrics.py` — dependency-free implementations of CER, PII metrics, DER, and role accuracy.
- `scripts/evaluate.py` — evaluates the included synthetic JSONL sample and prints a scorecard.
- `scripts/compare_conditions.py` — compares the same utterances across conditions and reports language-specific character error rates.
- `examples/synthetic_predictions.jsonl` — clearly synthetic multilingual examples.
- `tests/` — unit tests for core metric behavior.

## Quick start

```bash
python -m pip install -e .
python scripts/evaluate.py examples/synthetic_predictions.jsonl
python scripts/compare_conditions.py examples/paired_transcripts.jsonl
python -m unittest discover -s tests
```

The pipeline scorecard gives each utterance equal weight when averaging CER. The controlled comparison weights by reference character count. PII hits are matched to distinct values within the same record, so a prediction on a different call cannot receive credit. The unit tests include this case.

## Design principles

- Evaluate the full workflow, not ASR alone.
- Report language-specific performance instead of hiding minority-language errors in a single average.
- Optimize recall for high-risk PII detection, then route uncertain cases to human review.
- Keep model providers behind adapters so the benchmark is reproducible when APIs or models change.
- Treat synthetic evaluation as a Go/No-Go screen, not evidence of production readiness.

## Limitations

- The public examples are intentionally small and synthetic.
- The repository demonstrates evaluation logic, not vendor API integrations.
- DER is calculated from supplied miss, false-alarm, confusion, and reference-duration components; it does not perform timestamp alignment itself.
- Results may change materially with accents, code-switching, background noise, domain terminology, and speaker overlap.

## Author

Hao-Hsuan Chen (Danny) — Applied AI / ML, information retrieval, speech AI, and enterprise workflow automation.

## License

MIT. See [LICENSE](LICENSE).
