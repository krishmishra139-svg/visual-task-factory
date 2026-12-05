# Visual Task Factory

**Deterministic Synthetic Visual Benchmark, Independent Pixel-Based Validator & Multi-Provider Multimodal AI Evaluation Pipeline**

Built for **Track 2 of the Innodata AI Hackathon**, `visual-task-factory` generates seeded visual reasoning tasks (bar charts, structured tables, and occluded/overlapping geometric shapes), independently verifies ground truth against rendered image pixels, and benchmarks multimodal AI models with strict JSON schema enforcement, 95% Wilson confidence intervals, and 3× repeatability testing.

---

## Demonstration Video


## PROJECT STRUCTURE
visual-task-factory/
├── generator.py                  # Deterministic synthetic image & manifest generator
├── validator.py                  # Independent pixel-based validator & mutation suite
├── evaluator.py                  # Multi-provider evaluation engine, metrics & dashboard builder
├── tests/                        # Automated pytest suite
├── submission_artifacts/         # Committed benchmark reports, dashboards & logs
├── TECHNICAL_EXPLANATION.md      # Detailed architecture, verification & methodology notes
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation


## Why Visual Task Factory?

Many visual benchmarks rely on static datasets (prone to training-data contamination) or trust generator metadata without verifying the rendered pixels. `visual-task-factory` solves both:

- **Deterministic Seeded Generation:** Reproducible synthetic datasets across three task families (`bar_chart`, `table_lookup`, `shape_counting`) and three difficulty tiers (`easy`, `medium`, `hard`).
- **Independent Pixel-Based Validation:** Verifies rendered images using pixel analysis and connected-component checks rather than trusting generator metadata, quarantining invalid tasks before any model is scored.
- **Strict JSON Output & Error Isolation:** Enforces a single-key `{"answer": "<value>"}` schema and separates **API/identity failures**, **format compliance failures**, and **visual reasoning mistakes**.
- **Transparent Model Identity Tracking:** Explicitly distinguishes between API-returned model verification (`VERIFIED`) and endpoint-URL-based identification (`ENDPOINT_IDENTIFIED`), never masking unverified routes.
- **Statistical Rigor & Repeatability:** Reports 95% Wilson score confidence intervals, per-task and per-difficulty breakdowns, and multi-run mean accuracy with standard deviation (labeling single-run variation as `N/A` rather than `0.0%`).
- **Quota-Safe Execution:** Built-in 1-image preflight checks, configurable request pacing, exponential backoff for transient HTTP errors, and run-reuse support (`reuse_existing_runs=True`) to respect free-tier daily API limits.

---

## Quick Start

```powershell
git clone [https://github.com/krishmishra139-svg/visual-task-factory.git](https://github.com/krishmishra139-svg/visual-task-factory.git)
cd visual-task-factory
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt