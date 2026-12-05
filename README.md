# Visual Task Factory

An automated, deterministic synthetic visual task generation, independent pixel-based validation, and multi-provider multimodal AI evaluation pipeline built for **Track 2 of the Innodata AI Hackathon**.

`visual-task-factory` generates seeded visual reasoning tasks (bar charts, structured tables, and occluded/overlapping geometric shapes), independently verifies ground truth against rendered image pixels, and benchmarks multimodal models with strict JSON schema enforcement, 95% Wilson confidence intervals, and 3× repeatability testing.

---

## Key Features

- **Deterministic Seeded Generation:** Reproducible visual datasets across three task families (`bar_chart`, `table_lookup`, `shape_counting`) and three difficulty tiers (`easy`, `medium`, `hard`).
- **Independent Pixel-Based Validation:** Verifies rendered images using pixel analysis and connected-component checks rather than blindly trusting generator metadata, quarantining invalid tasks before evaluation.
- **Strict JSON Output & Error Isolation:** Enforces a single-key `{"answer": "<value>"}` schema and tracks **API/identity failures**, **format compliance failures**, and **visual reasoning mistakes** separately.
- **Transparent Model Identity Tracking:** Distinguishes between API-returned model verification (`VERIFIED`), endpoint-URL-based identification (`ENDPOINT_IDENTIFIED`), and dynamic multi-model routes (`DYNAMIC_ROUTER_MULTI_MODEL`).
- **Statistical Rigor & Repeatability:** Reports 95% Wilson score confidence intervals, per-task/per-difficulty breakdowns, and multi-run mean accuracy with standard deviation (labeling single-run variation as `N/A` rather than `0.0%`).
- **Quota-Safe Execution:** Built-in 1-image preflight checks, configurable request delays, exponential backoff for transient HTTP errors, and run-reuse support to respect free-tier daily API limits.

---

## Quick Start

```powershell
git clone [https://github.com/krishmishra139-svg/visual-task-factory.git](https://github.com/krishmishra139-svg/visual-task-factory.git)
cd visual-task-factory
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt