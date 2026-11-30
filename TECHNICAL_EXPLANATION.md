# Technical Explanation — Visual Task Factory

## 1. Architecture & Core Design Decisions
Visual Task Factory decouples visual test synthesis from model inference and deterministic grading across three modular layers:
- **Programmatic Ground-Truth Synthesis (`generator.py`):** Ground-truth labels and exact numeric targets are computed *prior* to rendering via `matplotlib` and `Pillow`. This eliminates human annotation bias and guarantees 100% verified answers.
- **Resilient Multimodal Inference & Deterministic Grader (`evaluator.py`):** Queries multimodal vision models via the `google-genai` SDK with exponential backoff and model fallback (`gemini-3.5-flash-lite`, `gemini-4-hydrogen`, `gemini-3.8-flash`). Responses undergo type-aware normalization (`integer` extraction and punctuation-stripped `exact_string` normalization) before strict comparison against ground truth.
- **CLI Orchestration (`cli.py`):** Built with `Click` to provide reproducible, parameterized execution (`--count`, `--difficulty`, `--seed`, `--dry-run`).

## 2. Meaningful Task Variation Strategy
Rather than varying numbers on a single static template, the generator produces three distinct visual reasoning domains across three difficulty tiers (`easy`, `medium`, `hard`):
1. **Data Charts (`bar_chart`):** Scales from labeled 4-bar maximum identification (`easy`) to 8-bar rotated-label charts with tightly clustered values (`±1–5` deltas) requiring second-highest rank discrimination (`hard`).
2. **Spatial & Object Counting (`shape_counting`):** Scales from 8 non-overlapping colored shapes (`easy`) to 24 dense, partially overlapping circles and squares across 5 colors (`hard`) to stress-test visual object-color binding and occlusion handling.
3. **Structured Table Lookup (`table_lookup`):** Renders dense unshaded SKU-metric grids (`hard`) to evaluate row-column visual alignment and OCR precision.

## 3. Validation & Mutation Testing Evidence
`test_verifier.py` enforces automated validation using `pytest`:
- **Artifact Integrity:** Confirms image generation, schema completeness, and non-empty ground-truth values.
- **Format Tolerance:** Confirms valid formatting variations (e.g., `"1,250 units"` vs. `"1250"`) grade accurately.
- **Mutation Testing:** Deliberately injects incorrect, hallucinated, and empty responses to verify the grader strictly assigns `0.0` (zero false positives).

## 4. Empirical Findings
Evaluating `gemini-3.5-flash-lite` on `hard` tasks achieved **88.89% overall accuracy (8/9)**:
- `bar_chart`: **100.0% (3/3)**
- `table_lookup`: **100.0% (3/3)**
- `shape_counting`: **66.67% (2/3)** — revealing that dense overlapping geometry remains a primary failure mode (`Overlapping Object Miscount`) even when chart and table reading succeed.

## 5. Declared Models & Tools
- **Language & Libraries:** Python 3.12, `matplotlib`, `Pillow`, `Click`, `pytest`, `google-genai`
- **Evaluated Models:** Google `gemini-3.5-flash-lite` (primary), with fallback support for `gemini-4-hydrogen` and `gemini-3.8-flash`
- **Containerization:** Docker (`python:3.12-slim`)