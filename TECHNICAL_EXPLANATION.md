# Technical Explanation: Visual Task Factory

## 1. Problem Statement & Practical Application
Static public Vision-Language Model (VLM) benchmarks suffer from **training-data contamination**, **annotation noise**, and **inability to isolate fine-grained perceptual failure modes** (such as visual occlusion vs. text-label confusion). **Visual Task Factory** solves this by programmatically synthesizing fresh, parameterized visual reasoning tasks with **independently verified ground truth** and evaluating frontier multimodal models across two independent API providers (**Google Gemini** and **Groq Cloud**). Practically, this enables continuous, contamination-free regression testing for document-intelligence, automated chart auditing, and warehouse SKU-table extraction pipelines.

---

## 2. Why Visual Errors Matter
In real-world enterprise deployments (financial chart parsing, inventory table extraction, and visual inspection), minor visual perception errors cause silent downstream failures:
* **Off-by-one counting errors** under partial occlusion or similar color distractors corrupt inventory and defect counts.
* **Axis-label or column-alignment swaps** cause models to attribute a peak metric to the wrong category or SKU.
* **Unverified model routing or loose answer parsing** masks whether an error came from visual misperception, JSON formatting noncompliance, or an upstream API substitution.

---

## 3. Selected Image Families
The benchmark covers three complementary visual reasoning primitives:
1. **Data Charts (`bar_chart`):** Vertical bar plots testing magnitude comparison (`highest` vs. `lowest`), bar-to-x-axis category alignment, and tolerance to rotated labels (`45°` in `hard` mode) and tight numeric deltas.
2. **Spatial & Object Counting (`shape_counting`):** Multi-object geometric scenes (`circle`, `square`, `triangle`) testing attribute binding (`color` + `shape`) across three calibrated occlusion and clutter regimes.
3. **Structured Table Lookup (`table_lookup`):** Multi-row SKU inventory grids (`SKU`, `Units`, `Price`, `Stock`) testing dense OCR, row-column intersection alignment, and resistance to adjacent-cell distractors.

---

## 4. Synthetic Image-Generation Methodology
`generator.py` uses deterministic seeded random number generators (`random.Random(seed)`) to synthesize images via **Matplotlib** (`bar_chart`, `table_lookup`) and **Pillow** (`shape_counting`):
* **Bar Charts:** Samples 4 (`easy`), 6 (`medium`), or 8 (`hard`) distinct category labels with **strictly unique integer values** (`len(values) == len(set(values))`) to eliminate tie ambiguity.
* **Shape Counting (Three Calibrated Regimes):**
  * **Level 1 (`easy` — Clear objects):** 6–9 shapes, `0%` overlap (`visible_ratio == 1.0`), distinct high-contrast colors (`red`, `blue`, `green`, `yellow`), radii `24–34 px`.
  * **Level 2 (`medium` — Moderate complexity):** 11–15 shapes, controlled boundary overlap (`<= 25%` occlusion, `visible_ratio >= 0.75`), tighter spacing, radii `18–28 px`.
  * **Level 3 (`hard` — Difficult scenes):** 16–22 shapes, partial occlusion (`<= 45%` occlusion, `visible_ratio >= 0.55`), smaller radii (`14–23 px`), and similar color distractors (`red`/`crimson`, `blue`/`navy`, `green`/`teal`).
* **Table Lookup:** Generates 4 (`easy`), 6 (`medium`), or 9 (`hard`) unique `SKU-XXX` rows with alternating row shading and dark bold headers.

---

## 5. Ground-Truth Generation
Every generated task records structured scene state in `manifest.json` (`labels`/`values` for charts; `columns`/`rows` for tables; per-object `object_id`, `shape`, `color`, `bbox`, `layer_order`, `intended_area_px`, `visible_area_px`, `visible_ratio`, and `is_identifiable` for shapes). Crucially, `shape_counting` ground truth is **never computed from intended placement counts**; it is computed strictly from objects verified to meet their difficulty's minimum visible pixel threshold (`1.00`, `0.75`, or `0.55`).

---

## 6. Independent Verification Methodology
`validator.py` decouples verification from generation by inspecting the **actual saved PNG pixels** before any task is allowed into evaluation:
1. **Shape Pixel-Mask & RGB Verification:** Reconstructs layer occlusion masks from stored bounding boxes, verifies `visible_ratio >= min_visibility_ratio`, samples unoccluded interior PNG pixels to confirm rendered RGB color matches the expected palette (`PIXEL_COLOR_MISMATCH`), and recounts visible targets directly from verified pixels.
2. **Chart Bar-Height & X-Axis Label OCR:** Scans painted bar columns in the PNG to measure exact bar pixel heights and x-centers, runs bitmap template OCR (`DejaVuSans` glyph correlation) directly beneath each bar baseline to verify the rendered x-axis category label (`CHART_XLABEL_MISMATCH`), and verifies monotonic height ranking.
3. **Table Grid Segmentation & Cell-Level OCR:** Detects horizontal and vertical table grid borders in the PNG, crops header and data cells, runs template OCR on headers, SKU keys, and the target data cell (`TABLE_OCR_CELL_MISMATCH`), and verifies the rendered cell matches `ground_truth`.
4. **Mutation Testing (`test_mutation.py` & `cli.py mutation-test`):** Deliberately injects 10 classes of faults (off-by-one answers, erased PNG shapes, swapped chart x-axis labels, bar ties, forced 100% overlap, out-of-bounds boxes, PNG-vs-metadata table cell mismatches, missing metadata keys, sabotaged generator visibility, and sabotaged validator rubber-stamping), achieving a **100% mutant kill rate**.

---

## 7. Model Evaluation Architecture

```text
[Seeded Generator] ──► [Rendered PNG + Manifest] ──► [Independent Visual Validator (validator.py)]
                                                                │
                                          ┌─────────────────────┴─────────────────────┐
                                          ▼ (Rejected + Code)                         ▼ (Verified)
                                 [Quarantine Report]                   [Strict Provider Dispatcher (evaluator.py)]
                                                                         ├── Google Gemini   (query_gemini)
                                                                         └── Groq Cloud      (query_groq)
                                                                                      │
                                                                                      ▼
                                                              [1-Key JSON Parser + Identity Check + 95% CI]