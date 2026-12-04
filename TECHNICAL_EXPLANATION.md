# Technical Explanation: Visual Task Factory

## 1. End-to-End Architecture

```text
+-----------------------------------------------------------------------+
|                       1. TASK GENERATION (generator.py)               |
|  Seeded deterministic generation across 3 families & 3 difficulties:  |
|  - shape_counting (easy / medium / hard)                              |
|  - bar_chart      (single, grouped, stacked; 45 deg hard x-labels)    |
|  - table_lookup   (DejaVuSans / DejaVuSansMono, alternating rows)     |
|  Output: PNG images + manifest.json (pre-locked ground truth)         |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|                  2. INDEPENDENT VALIDATION (validator.py)             |
|  Audits every rendered PNG against manifest ground truth:             |
|  - Shapes: blind RGB connected-component detection + pixel-mask math  |
|  - Charts: bar pixel-column scanning + slanted x-label template OCR   |
|  - Tables: header/grid segmentation + LANCZOS shift-aligned OCR       |
|  - Audit:  12-mutant fault-injection suite (run_mutation_suite)       |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|               3. MULTIMODAL EVALUATION (evaluator.py)                 |
|  - Quarantines any task failing validate_single_task() before scoring |
|  - Queries Google Gemini & Groq Cloud with strict JSON prompt         |
|  - Verifies API-returned model IDs (quarantines unverified outputs)   |
|  - Separates api_failure, format_failure, and model_mistake           |
|  - Reports accuracy, 95% Wilson CI, latency, and token usage          |
+-----------------------------------------------------------------------+
```

---

## 2. Synthetic Image Generation & Ground-Truth Creation (`generator.py`)

Each task is generated from an explicit random seed so every image and manifest entry is reproducible:

* **Shape Counting (`shape_counting`):** Draws colored geometric primitives (`square`, `circle`, `triangle`) using the reference RGB palette (`red`, `blue`, `green`, `yellow`, `crimson`, `navy`, `teal`, `amber`). Visibility thresholds are enforced by difficulty:
  * `easy`: `1.00` (non-overlapping)
  * `medium`: `>= 0.75` unoccluded area
  * `hard`: `>= 0.55` unoccluded area
  * Ground truth is computed from the count of visible target `(color, shape)` objects that meet the difficulty visibility threshold. *(Verify exact per-difficulty object count ranges against `generator.py`.)*
* **Bar Charts (`bar_chart`):** Generates single-series, grouped multi-series, and stacked multi-series bar charts with strictly unique target values (no ties). At `hard` difficulty, x-axis category labels (`Alpha`–`Kappa`) are rotated 45°. Ground truth is the category label corresponding to the highest or lowest effective bar value.
* **Table Lookups (`table_lookup`):** Renders structured SKU inventory tables (`SKU-100`, `SKU-101`, ...) with dark header bands (`#2d3748`), alternating row shading, and `DejaVuSans` / `DejaVuSansMono` typography. Any applied rotation/skew is recorded in `metadata["skew_degrees"]` (0.0° when unrotated). Ground truth is the exact string/numeric cell value for the queried `(SKU, Column)` pair.

---

## 3. Independent Visual Validation (`validator.py`)

Every generated task is verified directly from its rendered PNG before evaluation:

* **Shape Verification (`validate_shape_task_visually`):**
  * Runs `blind_detect_colored_blobs_from_pixels()` directly on raw RGB pixels without reading bounding boxes or layer order. On non-overlapping (`easy`) scenes, it checks exact `(color, shape)` blob counts via fill-ratio classification (`square >= 0.86`, `circle >= 0.66`, `triangle < 0.66`). On overlapping (`medium`/`hard`) scenes, it verifies outline-separated target-color pixel regions.
  * Independently recomputes unoccluded pixel masks (`_independent_scene_visibility`) and checks that visible pixels match the expected RGB color (`>= 55%` pixel match within Euclidean distance `65.0`) and difficulty visibility threshold.
* **Bar Chart Verification (`validate_bar_chart_visually`):**
  * Scans vertical pixel columns directly in the PNG to detect rendered bars, verify bar count, and confirm rendered bar-height rank ordering matches the underlying data values.
  * Extracts x-axis label crops (including 45° slanted crops via `_extract_slanted_bar_label_crop`) and matches them against candidate labels using template OCR.
* **Table Lookup Verification (`validate_table_lookup_visually`):**
  * Applies inverse rotation when `skew_degrees != 0.0`, locates the dark header band and horizontal grid rules (`_extract_table_cell_grid`), and normalizes alternating row backgrounds using the 85th-percentile interior luminance (`_normalize_cell_background`).
  * Resizes ink bounding boxes with `LANCZOS` resampling and matches headers, SKU IDs, and target numeric cells using shift-aligned normalized squared error (`_template_similarity`) with prefix-aware suffix weighting (`0.30` full + `0.70` suffix) so shared prefixes like `SKU-10` do not mask the final digit.

---

## 4. 12-Mutant Fault-Injection Audit (`run_mutation_suite`)

To verify that the validator catches real generation and file corruption bugs rather than rubber-stamping manifests, `run_mutation_suite()` injects 12 deterministic mutants and checks that each is rejected with the exact expected code:

| Mutant ID | Injected Fault | Expected Rejection Code |
| :--- | :--- | :--- |
| `MUT-01_off_by_one_ground_truth` | Manifest ground truth incremented by 1 | `GROUND_TRUTH_MISMATCH` |
| `MUT-02_removed_object_from_png` | Target shape erased from PNG pixels | `PIXEL_COLOR_MISMATCH` |
| `MUT-03_swapped_chart_labels_in_png` | X-axis label band horizontally flipped in PNG | `CHART_XLABEL_MISMATCH` |
| `MUT-04_chart_value_tie` | Duplicate bar values introduced | `CHART_VALUE_TIE` |
| `MUT-05_forced_object_overlap` | Two shapes forced onto identical bbox | `OCCLUSION_BELOW_THRESHOLD` |
| `MUT-06_out_of_bounds_position` | Shape bbox placed outside canvas bounds | `OUT_OF_BOUNDS_POSITION` |
| `MUT-07_incorrect_rendered_table_value` | Table metadata/GT altered relative to PNG cell | `TABLE_OCR_CELL_MISMATCH` |
| `MUT-08_corrupted_task_metadata` | Required `ground_truth` key deleted | `MISSING_MANIFEST_FIELDS` |
| `MUT-09_incorrect_shape_color_in_png` | Shape repainted purple in PNG pixels | `PIXEL_COLOR_MISMATCH` |
| `MUT-10_generator_incorrect_ground_truth` | Manifest ground truth replaced with `"99"` | `GROUND_TRUTH_MISMATCH` |
| `MUT-11_corrupted_image_file` | PNG file overwritten with invalid bytes | `CORRUPTED_IMAGE_FILE` |
| `MUT-12_sabotaged_validator_detected` | Verifies sabotaged pass-all verdict is caught | `VALIDATOR_SABOTAGE_CAUGHT` |

---

## 5. Evaluation Methodology & Reliability Hardening (`evaluator.py`)

* **Pre-Evaluation Quarantine:** Every task is checked with `validate_single_task()`. Invalid tasks are quarantined and excluded from model scoring, with `total_tasks_generated`, `total_tasks_evaluated`, and `total_tasks_quarantined` tracked separately.
* **Strict Single-Key JSON Grading:** Prompts require `{"answer": "<value>"}`. `parse_strict_json_answer()` rejects prose, markdown outside JSON, missing/extra keys, booleans, nulls, lists, and multi-number hedges.
* **Model Identity Verification:** `verify_model_identity()` compares the API-returned model ID against the requested model; missing or mismatched IDs are quarantined under `UNVERIFIED_MODEL_IDENTITY` so unverified model accuracy is never published.
* **Separated Failure Taxonomy:** Every task outcome is classified into one of four mutually exclusive groups:
  1. `model_correct`
  2. `model_mistake` (valid JSON, wrong visual answer)
  3. `format_failure` (non-JSON or invalid scalar format)
  4. `api_failure` (HTTP/network/timeout or unverified model identity)
* **Statistical Reporting:** Reports both end-to-end and answered-only accuracy with 95% Wilson score confidence intervals (`wilson_confidence_interval`), average latency (`avg_latency_ms`), token usage, and per-task-type / per-difficulty breakdowns. Offline simulated runs are always explicitly labeled `OFFLINE_SIMULATED_*` and never mixed with `LIVE_*` results.