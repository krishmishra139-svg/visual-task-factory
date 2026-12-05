# Technical Explanation: Visual Task Factory

## 1. Pipeline Architecture

`visual-task-factory` is a deterministic, four-stage visual benchmarking pipeline designed to evaluate multimodal AI models without relying on static, contamination-prone datasets or unverified generator metadata.

1. **Deterministic Seeded Generation (`generator.py`):** Generates stratified synthetic visual tasks across three task families (`shape_counting`, `bar_chart`, `table_lookup`) and three difficulty tiers (`easy`, `medium`, `hard`) using fixed random seeds.
2. **Independent Visual Validation (`validator.py`):** Verifies every rendered PNG directly from pixel data before evaluation. Tasks that fail pixel-level checks are quarantined and never mixed into model accuracy.
3. **Multi-Provider Evaluation (`evaluator.py`):** Queries live multimodal APIs with strict single-key JSON schema enforcement (`{"answer": "<value>"}`), exponential backoff, and pacing delays.
4. **Statistical Reporting & Auditability (`submission_artifacts/`):** Separates pipeline stages into an explicit 4-stage funnel (`Generated` → `Validated` → `Evaluated` → `Correct / Visual Mistake / Format Error`), computes 95% Wilson confidence intervals, measures 3× repeatability, and archives the exact manifest, images, and per-task raw model replies.

---

## 2. Independent Visual Verification & Mutation Testing

A core failure mode in synthetic benchmarks is trusting generator metadata (bounding boxes, labels, or cell values) when the rendered image actually contains overlapping text, clipped bars, or heavily occluded shapes.

- **Shape Counting (`shape_counting`):** Uses a blind connected-component pixel detector (`blind_detect_colored_blobs_from_pixels`) that scans raw RGB pixels without reading generator coordinates. On non-overlapping scenes it verifies exact shape+color blob counts; on overlapping scenes it verifies both distinct visible target-color regions and actual rendered pixel visibility ratios against per-difficulty thresholds (`easy: 1.00`, `medium: 0.75`, `hard: 0.55`).
- **Bar Charts (`bar_chart`):** Scans rendered bar columns directly from the PNG to verify bar count, relative bar heights, and rank ordering, then crops and template-matches x-axis labels (including 45°-rotated labels on `hard` tasks).
- **Table Lookup (`table_lookup`):** Detects the dark header band and grid rules directly from the grayscale image (correcting for skew), segments individual cells, and runs shift-aligned template OCR against headers, row SKUs, and target numeric values.
- **Mutation Testing (`run_mutation_suite`):** Intentionally injects 13 controlled defects (off-by-one ground truth, removed objects, swapped chart labels, tied values, forced overlap, out-of-bounds boxes, altered table values, corrupted PNGs, and PNG-only 70% occlusion without touching metadata) to prove the validator catches faults rather than rubber-stamping outputs.

---

## 3. Supported Providers & Model Identity Verification

The evaluation engine supports five provider adapters (`gemini`, `cloudflare`, `zai`, `mistral`, `groq`), with the primary 3-provider live benchmark using fixed models across **Google Gemini**, **Cloudflare Workers AI**, and **Z.AI** (replacing `openrouter/free`, which dynamically routed across multiple models and caused high formatting failure rates).

| Provider | Fixed Model Evaluated | Required Env Var(s) | Identity Verification Status |
| :--- | :--- | :--- | :--- |
| **Google Gemini** | `gemini-3.5-flash-lite` | `GEMINI_API_KEY` | `VERIFIED` (API-returned `model_version` checked) |
| **Z.AI** | `zai/glm-4.6v-flash` | `ZAI_API_KEY` | `VERIFIED` (API-returned `model` field checked) |
| **Cloudflare Workers AI** | `cloudflare/@cf/meta/llama-3.2-11b-vision-instruct` | `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | `UNVERIFIED_ENDPOINT_ONLY` (native `/ai/run/` endpoint does not echo a model ID in its JSON response) |

---

## 4. Metrics, Funnel Separation & 3× Repeatability

To prevent API outages or formatting issues from being disguised as visual reasoning errors, every report separates:

1. **Tasks Generated** vs. **Tasks Validated** (invalid tasks are quarantined).
2. **Tasks Evaluated by Model** vs. **API / Identity Failures**.
3. **Model Correct** vs. **Visual Reasoning Mistakes** vs. **Format Compliance Failures** (non-JSON or wrong-key outputs are strictly rejected, never silently coerced).

**Repeatability Protocol:** Each model is evaluated across **3 runs (`runs_completed: 3`)** on the exact same 45-task stratified manifest (`15 easy / 15 medium / 15 hard`, `seed=42`). Mean accuracy and sample standard deviation (`±σ`) are computed across the 3 runs; if a single run is ever recorded (`runs_completed: 1`), variation is explicitly reported as `N/A` rather than `0.0%`.

---

## 5. Real-World Applications

These three synthetic task families directly mirror high-frequency visual reasoning primitives used in production document and analytics workflows:

- **Business Intelligence & Executive Reporting (`bar_chart`):** Automated extraction of extrema and comparisons from multi-series or rotated-label charts embedded in slide decks and PDFs where raw CSV exports are unavailable.
- **Financial & Supply-Chain Auditing (`table_lookup`):** High-precision cell lookup in dense, monospaced, or slightly skewed invoices, inventory manifests, and financial statements.
- **Manufacturing QA & Visual Inspection (`shape_counting`):** Counting target components on crowded surfaces or conveyor feeds where partial occlusion requires distinguishing identifiable objects from obscured fragments.

---

## 6. Why Visual & Formatting Errors Matter

In downstream automated pipelines, visual reasoning mistakes and schema violations have distinct operational costs:

- **Silent Numerical Corruption (Visual Mistakes):** Misreading a single SKU value in a financial table or miscounting occluded parts in QA introduces silent data corruption that passes downstream type checks unless caught by human review.
- **Pipeline Breakage (Format Failures):** Returning prose or malformed JSON instead of the required `{"answer": "<value>"}` schema breaks automated parsers. Isolating format failures from visual mistakes tells engineering teams whether a model needs better prompting/structured-output enforcement or fundamentally lacks visual perception accuracy.
- **Auditability & Reproducibility:** Archiving the exact manifest, rendered PNGs, and per-task raw model replies alongside SHA-256 hashes ensures any reported accuracy figure can be independently re-graded and verified.