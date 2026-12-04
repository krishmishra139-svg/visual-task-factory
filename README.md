# Visual Task Factory

A reproducible synthetic visual benchmark generator, independent pixel-level validator, mutation-testing suite, and multi-provider multimodal LLM evaluation pipeline.

## Architecture Overview

```text
generator.py  ──►  Synthetic PNGs + manifest.json (shape_counting, bar_chart, table_lookup)
                         │
                         ▼
validator.py  ──►  Independent visual verification (blind blob detection + pixel masks + template OCR)
                   + 12-mutant fault-injection suite (run_mutation_suite)
                         │
                         ▼
evaluator.py  ──►  Strict JSON grading ({"answer": <scalar>}) across Gemini & Groq
                   + Wilson 95% CI, multi-seed stats, and separated API/format/reasoning errors
```

---

## Installation & Setup

### Prerequisites
- Python 3.10+
- Docker (optional, for containerized verification)

### Local Setup (PowerShell)
```powershell
git clone [https://github.com/krishmishra139-svg/visual-task-factory.git](https://github.com/krishmishra139-svg/visual-task-factory.git)
cd visual-task-factory
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Environment Variables
Live model evaluation uses free-tier multimodal endpoints. Set only the keys for the providers you plan to evaluate:

```powershell
$env:GEMINI_API_KEY="your_gemini_api_key"
$env:GROQ_API_KEY="your_groq_api_key"
```

*Note: Dataset generation, visual validation, mutation testing, `pytest`, and `dry_run=True` evaluations run completely offline with zero API calls.*

---

## Core Commands

### 1. Run Full Verification Suite (34 Tests)
```powershell
pytest -v
```

### 2. Generate & Validate a Stratified Dataset
```powershell
python -c "from generator import generate_stratified_dataset; from validator import validate_dataset; generate_stratified_dataset(easy_count=10, medium_count=10, hard_count=10, output_dir='generated_tasks', seed=42); print(validate_dataset('generated_tasks/manifest.json', 'submission_artifacts/validation_report.json'))"
```

### 3. Run the 12-Mutant Validator Audit
```powershell
python -c "from validator import run_mutation_suite; print(run_mutation_suite())"
```

### 4. Run Multi-Seed Statistical Validation (Offline Baseline)
```powershell
python -c "from evaluator import evaluate_multiseed; print(evaluate_multiseed(seeds=[42, 101, 202], easy_per_seed=10, medium_per_seed=10, hard_per_seed=10, dry_run=True))"
```

### 5. Run Cross-Provider Model Comparison (Gemini + Groq)
```powershell
python -c "from evaluator import compare_models; print(compare_models(models=['gemini-3.5-flash-lite', 'gemini-2.5-flash', 'groq/meta-llama/llama-4-scout-17b-16e-instruct'], auto_generate_count=30, dry_run=False))"
```

### 6. Build & Verify via Docker
```powershell
docker build --no-cache -t visual-task-factory .
```

---

## Technical Explanation

### 1. Synthetic Image Generation & Ground-Truth Creation (`generator.py`)
Tasks are deterministically seeded across three visual families and three difficulty tiers (`easy`, `medium`, `hard`):
- **Shape Counting (`shape_counting`):** Renders geometric primitives (`square`, `circle`, `triangle`) with controlled color palettes and difficulty-scaled occlusion thresholds (`easy`: `1.00` non-overlapping, `medium`: `≥0.75` visible, `hard`: `≥0.55` visible). Ground truth is computed directly from the rendered scene geometry and visibility ratios.
- **Bar Charts (`bar_chart`):** Generates single-series, grouped, and stacked multi-series charts with unique target values (no ties) and 45° rotated x-axis labels at `hard` difficulty. Ground truth is derived from the highest or lowest effective bar value.
- **Table Lookups (`table_lookup`):** Renders structured SKU tables with alternating row shading, monospaced fonts (`DejaVuSansMono`), slight rotation/skew, and compression stress at `medium`/`hard` levels. Ground truth is the exact cell value for the queried `(SKU, Column)` pair.

### 2. Independent Visual Validation (`validator.py`)
Every generated task is audited directly against its rendered PNG before evaluation:
- **Shape Verification:** Runs `blind_detect_colored_blobs_from_pixels()` directly on raw RGB pixels—performing exact shape+color blob counting on non-overlapping scenes and outline-separated target-color region verification on overlapping scenes—paired with independent pixel-mask occlusion recomputation to verify exact visibility ratios.
- **Bar Chart Verification:** Scans rendered bar pixel columns directly from the PNG to verify bar count and height-rank ordering, and extracts x-axis tick crops (including slanted 45° crops) for template-based glyph matching.
- **Table Verification:** De-skews rotated tables, locates the dark header band and horizontal grid rules to segment cells, normalizes alternating row backgrounds, and matches headers, SKU IDs, and numeric cells using LANCZOS-resampled, shift-aligned template OCR with prefix-aware suffix weighting (`SKU-105` vs `SKU-108`).
- **Mutation Testing:** `run_mutation_suite()` injects 12 synthetic faults (off-by-one ground truth, erased objects, swapped chart labels, tied bar values, forced overlap, out-of-bounds boxes, altered table values, missing manifest keys, wrong colors, corrupted PNG bytes, and validator sabotage) and verifies that each mutant is killed with the expected rejection code.

### 3. Evaluation Methodology (`evaluator.py`)
- **Pre-Validation Quarantine:** Every task in a manifest is checked via `validate_single_task()`. Invalid tasks are quarantined and reported separately (`total_tasks_generated`, `total_tasks_evaluated`, `total_tasks_quarantined`) so corrupted items never skew model accuracy.
- **Strict JSON Grading:** Models are prompted to return `{"answer": "<value>"}`. `parse_strict_json_answer()` rejects prose, extra keys, and multi-number hedges.
- **Model Identity Verification:** Compares the API-returned model ID against the requested model and quarantines unverified responses.
- **Error Separation & Statistics:** Separates `api_failure`, `format_failure`, and `model_mistake` outcomes, reporting both end-to-end and answered-only accuracy with 95% Wilson confidence intervals (`wilson_confidence_interval`), latency, and token usage.

---

## Sample Outputs

### Validation Report (`submission_artifacts/validation_report.json`)
```json
{
  "total_tasks": 30,
  "accepted_tasks": 30,
  "rejected_tasks": 0,
  "pass_rate_pct": 100.0,
  "rejection_reason_summary": {}
}
```

### Multi-Seed Statistical Report (`submission_artifacts/multiseed_statistical_report.json`)
```json
{
  "seeds": [42, 101],
  "tasks_per_seed": 9,
  "total_tasks_generated": 18,
  "total_tasks_evaluated": 16,
  "total_tasks_quarantined": 2,
  "mean_accuracy_pct": 75.0,
  "std_dev_across_seeds_pct": 0.0,
  "pooled_ci_95_pct": [50.5, 89.82]
}
```

---

## Known Limitations
- **Overlapping Shape Geometry:** Blind connected-component pixel detection runs across all scenes (exact shape+color counts on non-overlapping scenes and outline-separated target-color region checks on overlapping scenes), while exact per-object visibility ratios under heavy occlusion still rely on independent pixel-mask recomputation from scene geometry.
- **Template OCR Scope:** Glyph matching targets `DejaVuSans` and `DejaVuSansMono` typography and degrades gracefully under severe blur, extreme downscaling, or heavy JPEG compression.
- **Free-Tier API Rate Limits:** Live cross-provider evaluations (`gemini-3.5-flash-lite`, `gemini-2.5-flash`, `groq/meta-llama/llama-4-scout-17b-16e-instruct`) are subject to provider rate limits and daily quotas; transient HTTP 429/5xx errors are retried with exponential backoff and isolated under `api_failure_analysis`.

## Demo Video
- *(Add your uploaded demo video link here)*