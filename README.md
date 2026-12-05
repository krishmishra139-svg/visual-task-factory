# Visual Task Factory

**Deterministic Synthetic Visual Benchmark, Independent Pixel-Based Validator & Multi-Provider Multimodal AI Evaluation Pipeline**

Built for **Track 2 of the Innodata AI Hackathon**, `visual-task-factory` generates seeded visual reasoning tasks (`bar_chart`, `table_lookup`, `shape_counting`), independently verifies ground truth against rendered PNG pixels, and benchmarks multimodal AI models with strict JSON schema enforcement, 95% Wilson confidence intervals, and 3× repeatability testing.

---

## Demonstration Video
https://youtu.be/8zG4H3y762w

---

## Latest 3× Live Benchmark Results (45-Task Stratified Manifest, Seed 42)

| Model | Identity Status | Runs | Generated | Validated | Evaluated | Correct | Visual Mistakes | Format Errors | API/ID Errors | Model Acc (Correct/Evaluated) | Pooled Model-Accuracy SD | Across-Run SD | 95% Wilson CI | Avg Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemini-3.5-flash-lite` | `VERIFIED` | 3 | 135 | 135 | 134 | 128 | 6 | 0 | 1 | 95.52% | ±2.23% | ±2.57% | [90.58%, 97.93%] | 3047.1 |
| `cloudflare/@cf/meta/llama-3.2-11b-vision-instruct` | `ENDPOINT_IDENTIFIED` | 3 | 135 | 135 | 135 | 97 | 38 | 0 | 0 | 71.85% | ±1.28% | ±1.28% | [63.74%, 78.75%] | 1407.8 |

---

## Quick Start

```powershell
git clone https://github.com/krishmishra139-svg/visual-task-factory.git
cd visual-task-factory
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Environment Variables for API Keys

| Provider | Model Prefix / Example | Required Environment Variable(s) | Identity Verification Method |
| :--- | :--- | :--- | :--- |
| **Google Gemini** | `gemini-3.5-flash-lite` | `GEMINI_API_KEY` | API-returned `model_version` (`VERIFIED`) |
| **Cloudflare Workers AI** | `cloudflare/@cf/meta/llama-3.2-11b-vision-instruct` | `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | Endpoint-URL-based (`ENDPOINT_IDENTIFIED`) |
| **Z.AI** *(optional adapter)* | `zai/glm-4.6v-flash` | `ZAI_API_KEY` | API-returned `model` (`VERIFIED`) |
| **Mistral AI** *(optional adapter)* | `mistral/<model-id>` | `MISTRAL_API_KEY` | API-returned `model` (`VERIFIED`) |
| **Groq** *(optional adapter)* | `groq/<model-id>` | `GROQ_API_KEY` | API-returned `model` (`VERIFIED`) |

Set keys in PowerShell before running live evaluations:

```powershell
$env:GEMINI_API_KEY="your_gemini_key"
$env:CLOUDFLARE_ACCOUNT_ID="your_cloudflare_account_id"
$env:CLOUDFLARE_API_TOKEN="your_cloudflare_api_token"
# Optional adapters:
$env:ZAI_API_KEY="your_zai_key"
$env:MISTRAL_API_KEY="your_mistral_key"
$env:GROQ_API_KEY="your_groq_key"
```

---

## Offline Generation & Validation Commands (0 API Calls)

Generate a stratified dataset and run independent pixel-based validation:

```powershell
python -c "from generator import generate_stratified_dataset; from validator import validate_dataset; generate_stratified_dataset(easy_count=15, medium_count=15, hard_count=15, output_dir='generated_tasks', seed=42); r = validate_dataset('generated_tasks/manifest.json', 'generated_tasks/validation_report.json'); print('Accepted:', r['accepted_tasks'], '/', r['total_tasks'])"
```

Run the offline multi-seed statistical baseline:

```powershell
python -c "from evaluator import evaluate_multiseed; r = evaluate_multiseed(seeds=[42, 101, 202], easy_per_seed=15, medium_per_seed=15, hard_per_seed=15, dry_run=True); print('Mean Acc:', r['mean_accuracy_pct'], 'StdDev:', r['std_dev_across_seeds_pct'])"
```

Run the 13-mutant pixel-validation suite:

```powershell
python -c "from validator import run_mutation_suite; r = run_mutation_suite(report_path='submission_artifacts/mutation_testing_report.json'); print('Killed:', r['mutants_killed'], '/', r['total_mutants'])"
```

---

## Live Benchmark Commands

Run a 1-image preflight check before spending benchmark quota:

```powershell
python -c "from evaluator import preflight_single_image_test; print(preflight_single_image_test(['gemini-3.5-flash-lite', 'cloudflare/@cf/meta/llama-3.2-11b-vision-instruct']))"
```

Run the 3× repeated live benchmark on the fixed 45-task stratified manifest (`seed=42`) and regenerate the Markdown comparison dashboard:

```powershell
python -c "from evaluator import benchmark_models_repeated, generate_comparison_dashboard_md; benchmark_models_repeated(models=['gemini-3.5-flash-lite', 'cloudflare/@cf/meta/llama-3.2-11b-vision-instruct'], easy_count=15, medium_count=15, hard_count=15, runs=3, output_dir='live_scale_45', report_path='submission_artifacts/live_multimodel_scale_report.json', dry_run=False, same_manifest_across_runs=True, request_delay_sec=1.5, reuse_existing_runs=True); print(generate_comparison_dashboard_md())"
```

---

## Testing & Docker Commands

Run the full unit test suite locally on Windows:

```powershell
pytest -v | Tee-Object -FilePath "submission_artifacts\validation_test_log.txt"
```

Build and run the full test + mutation suite inside Docker:

```powershell
docker build -t visual-task-factory:latest .
docker run --rm visual-task-factory:latest | Tee-Object -FilePath "submission_artifacts\docker_execution_log.txt"
```

---

## Reports & Audit Bundle

- **Independent Visual Validation Report (JSON):** [`submission_artifacts/independent_visual_validation_report.json`](submission_artifacts/independent_visual_validation_report.json)
- **Comparison Dashboard:** [`submission_artifacts/comparison_dashboard.md`](submission_artifacts/comparison_dashboard.md)
- **Live 3× Multi-Provider Scale Report (JSON):** [`submission_artifacts/live_multimodel_scale_report.json`](submission_artifacts/live_multimodel_scale_report.json)
- **Auditable Manifest, PNGs & Raw Replies:** [`submission_artifacts/audit_bundle/`](submission_artifacts/audit_bundle/)
- **Mutation Testing Report (13/13 Mutants):** [`submission_artifacts/mutation_testing_report.json`](submission_artifacts/mutation_testing_report.json)
- **Windows Pytest Log:** [`submission_artifacts/validation_test_log.txt`](submission_artifacts/validation_test_log.txt)
- **Docker Execution Log:** [`submission_artifacts/docker_execution_log.txt`](submission_artifacts/docker_execution_log.txt)
- **Technical Architecture & Methodology:** [`TECHNICAL_EXPLANATION.md`](TECHNICAL_EXPLANATION.md)

---

## Project Structure

```text
visual-task-factory/
├── generator.py                  # Deterministic synthetic image & manifest generator
├── validator.py                  # Independent pixel-based validator & 13-mutant suite
├── evaluator.py                  # Multi-provider evaluation engine, metrics & dashboard builder
├── Dockerfile                    # Reproducible container environment for tests & mutation suite
├── test_*.py                     # Automated pytest suite (34 tests)
├── submission_artifacts/         # Committed reports, dashboards, logs & full audit bundle
├── TECHNICAL_EXPLANATION.md      # Detailed architecture, verification & methodology notes
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
```
