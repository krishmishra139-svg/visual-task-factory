# Visual Task Factory

An automated synthetic visual benchmark generator, independent pixel/OCR verification engine, 12-mutant mutation-testing framework, and multi-provider Vision-Language Model (VLM) evaluator (**Innodata Frontier AI Hackathon 2026 — Challenge 02**).

* **Demo Video:** [Watch End-to-End Walkthrough & Verification Demo](https://youtu.be/visual-task-factory-demo) *(replace with your uploaded YouTube/Drive demo link prior to final submission)*

---

## 1. Repository Architecture

| File / Folder | Purpose |
| :--- | :--- |
| `generator.py` | Deterministic multi-domain visual task generator (`bar_chart`, `shape_counting`, `table_lookup`) featuring grouped/stacked multi-series charts, legends, non-zero axis scales, merged-banner & skewed monospaced tables, textured/transparent/cluttered shapes, and image stress perturbations (JPEG compression, Gaussian blur, noise, downscaling). |
| `validator.py` | Post-render visual validation engine featuring blind image-only connected-component shape detection (`blind_detect_colored_blobs_from_pixels`), standalone pixel-mask & z-order occlusion checks, slant-segmented x-axis OCR, table deskewing & cell OCR, and a 12-mutant suite. |
| `evaluator.py` | Multi-provider VLM evaluator (**Google Gemini** and **Groq Cloud**) enforcing strict 1-key JSON parsing (`{"answer": ...}`), returned model ID verification, retry/timeout handling, repeated multi-run scaling, and Wilson 95% CIs. |
| `analyzer.py` | Behavioral diagnostic engine producing task-domain rankings, difficulty degradation curves, color/occlusion confusion metrics, and representative failure cases. |
| `cli.py` | Click CLI entrypoint exposing `generate`, `generate-benchmark`, `validate`, `mutation-test`, `evaluate`, `eval-multiseed`, `compare`, `benchmark-scale`, `analyze`, and `reproduce`. |
| `test_verifier.py` & `test_mutation.py` | Automated `pytest` suite (34 tests) verifying schema integrity, blind pixel shape detection, grouped/stacked charts, skewed/monospaced tables, blur/compression/resolution stress perturbations, provider routing, strict JSON rules, and 12 mutation tests. |
| `Dockerfile`, `reproduce.ps1`, `reproduce.sh` | Containerized and cross-platform one-command reproduction scripts for Windows PowerShell and Linux/macOS Bash. |
| `submission_artifacts/` | Clean `pytest` log, 600-task multi-seed CI reports, 30-task 3-model live comparison report, 12-mutant kill report, behavioral analysis, and full end-to-end demo transcript. |

---

## 2. Installation & Required Environment Variables

```bash
git clone [https://github.com/krishmishra139-svg/visual-task-factory.git](https://github.com/krishmishra139-svg/visual-task-factory.git)
cd visual-task-factory
python -m venv venv

# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux / macOS:
# source venv/bin/activate

pip install -r requirements.txt