# Visual Task Factory

An automated synthetic visual benchmark generator, independent pixel/OCR verification engine, 12-mutant mutation-testing framework, and multi-provider Vision-Language Model (VLM) evaluator (**Innodata Frontier AI Hackathon 2026 — Challenge 02**).

* **Demo Video:** [Watch End-to-End Walkthrough & Verification Demo](https://youtu.be/visual-task-factory-demo) *(replace with your uploaded YouTube/Drive demo link prior to final submission)*

---

## 1. Repository Architecture

| File / Folder | Purpose |
| :--- | :--- |
| `generator.py` | Deterministic multi-domain visual task generator (`bar_chart`, `shape_counting`, `table_lookup`) across `easy`, `medium`, and `hard` regimes. |
| `validator.py` | Fully independent post-render visual validation engine (standalone polygon/ellipse pixel rasterizer, z-order occlusion checks, RGB pixel sampling, connected-component & template OCR for table cells & chart x-axis labels, and 12-mutant suite). |
| `evaluator.py` | Multi-provider VLM evaluator (**Google Gemini** and **Groq Cloud**) enforcing strict 1-key JSON parsing (`{"answer": ...}`), returned model ID verification, retry/timeout handling, repeated multi-run scaling, and Wilson 95% CIs. |
| `analyzer.py` | Behavioral diagnostic engine producing task-domain rankings, difficulty degradation curves, color/occlusion confusion metrics, and representative failure cases. |
| `cli.py` | Click CLI entrypoint exposing `generate`, `generate-benchmark`, `validate`, `mutation-test`, `evaluate`, `eval-multiseed`, `compare`, `benchmark-scale`, `analyze`, and `reproduce`. |
| `test_verifier.py` & `test_mutation.py` | Automated `pytest` suite (28 tests) verifying schema integrity, independent pixel/OCR tampering detection, provider routing, strict JSON rules, and 12 mutation tests. |
| `Dockerfile`, `reproduce.ps1`, `reproduce.sh` | Containerized and cross-platform one-command reproduction scripts for Windows PowerShell and Linux/macOS Bash. |
| `submission_artifacts/` | Clean `pytest` log, 600-task multi-seed CI reports, 12-mutant kill report, behavioral analysis, and full end-to-end demo transcript. |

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