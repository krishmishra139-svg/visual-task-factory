# Visual Task Factory

An automated synthetic visual benchmark generator and deterministic verification framework for evaluating multimodal AI models (**Innodata AI Hackathon — Track 2**).

## Overview
Visual Task Factory solves multimodal evaluation contamination and manual labeling bottlenecks by programmatically generating fresh visual tasks with **guaranteed, tie-free ground truth** prior to rendering, querying multimodal vision models, and grading outputs deterministically.

### Visual Task Domains (`easy`, `medium`, `hard`)
1. **Data Charts (`bar_chart`):** Evaluates value comparison and rank discrimination (including rotated x-axis labels and strictly unique close-delta values in `hard` mode).
2. **Spatial & Object Counting (`shape_counting`):** Evaluates attribute-shape binding (`red circle`, `blue square`, etc.) using bounding-box verified non-overlapping placement so 100% of target objects have unambiguous visual evidence.
3. **Structured Table Lookup (`table_lookup`):** Evaluates dense grid OCR and row-column alignment across multi-row SKU metric tables.

## Installation
1. Clone the repository and create a virtual environment:
   ```bash
   git clone [https://github.com/krishmishra139-svg/visual-task-factory.git](https://github.com/krishmishra139-svg/visual-task-factory.git)
   cd visual-task-factory
   python -m venv venv
   # Windows PowerShell:
   .\venv\Scripts\Activate.ps1