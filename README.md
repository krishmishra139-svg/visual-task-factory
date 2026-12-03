# Visual Task Factory

An automated synthetic visual benchmark generator and deterministic verification framework for evaluating frontier multimodal AI models (**Innodata AI Hackathon — Track 2**).

## Overview
Visual Task Factory programmatically generates synthetic visual reasoning tasks with **independently verified ground truth**, routes identical image + prompt payloads across **Google Gemini**, **OpenRouter**, and **Groq Cloud**, and reports accuracy with **95% Wilson score confidence intervals**.

### Visual Task Domains & Verified Difficulty Conditions
1. **Data Charts (`bar_chart`):** Strictly unique integer bar heights (zero tie ambiguity) with rotated x-axis labels and close-delta values in `hard` mode.
2. **Spatial & Object Counting (`shape_counting`):** Three independently validated visibility conditions verified via post-render per-object pixel occlusion masks:
   * **Level 1 (`easy` — Clear objects):** Strictly non-overlapping shapes (`100%` visible area, distinct colors/sizes).
   * **Level 2 (`medium` — Moderate complexity):** Controlled overlap (`>= 75%` visible area per object, closer spacing, 11–15 objects).
   * **Level 3 (`hard` — Difficult scenes):** Partial occlusion (`>= 55%` visible area per object, dense clutter, 16–22 objects, and similar color distractors).
3. **Structured Table Lookup (`table_lookup`):** Multi-row SKU metric grids testing dense OCR and row-column alignment.

---

## Setup & API Keys

```bash
git clone [https://github.com/krishmishra139-svg/visual-task-factory.git](https://github.com/krishmishra139-svg/visual-task-factory.git)
cd visual-task-factory
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# Linux / macOS:      source venv/bin/activate
pip install -r requirements.txt