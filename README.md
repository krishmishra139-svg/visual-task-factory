# Visual Task Factory

An automated synthetic visual benchmark generator and deterministic verification framework for evaluating frontier multimodal AI models (**Innodata AI Hackathon — Track 2**).

## Overview
Visual Task Factory eliminates benchmark contamination and manual annotation bottlenecks by programmatically generating fresh visual reasoning tasks with **verified, unambiguous ground truth** prior to image rendering, evaluating multiple frontier vision model families across **Google Gemini** and **OpenRouter** on identical inputs, and grading responses deterministically.

### Visual Task Domains (`easy`, `medium`, `hard`)
1. **Data Charts (`bar_chart`):** Evaluates value comparison and rank discrimination (rotated x-axis labels and strictly unique close-delta integer values in `hard` mode, guaranteeing zero tie ambiguity).
2. **Spatial & Object Counting (`shape_counting`):** Evaluates attribute-shape binding (`red circle`, `blue square`, etc.) using bounding-box verified non-overlapping placement so 100% of target objects have unambiguous visual evidence.
3. **Structured Table Lookup (`table_lookup`):** Evaluates dense grid OCR and row-column alignment across multi-row SKU metric tables.

---

## Installation & Setup

1. **Clone the repository and create a virtual environment:**
   ```bash
   git clone [https://github.com/krishmishra139-svg/visual-task-factory.git](https://github.com/krishmishra139-svg/visual-task-factory.git)
   cd visual-task-factory
   python -m venv venv