# Model Behavioral & Error Analysis (`offline-simulated-baseline`)

- **Provider:** `offline_simulation` | **Tasks Evaluated:** `496`
- **Overall Accuracy:** `75.4%` (95% Wilson CI: `[71.43, 78.99]`)

## 1. Visual Task Strengths & Weaknesses
- **Best Performing Domain:** `bar_chart` — **78.57%** (95% CI: `[71.76, 84.1]`)
- **Highest-Error Domain:** `shape_counting` — **71.69%** (95% CI: `[64.4, 77.99]`)

| Task Domain | Passed / Total | Accuracy | 95% Wilson CI |
| :--- | :---: | :---: | :---: |
| `bar_chart` | 132/168 | 78.57% | `[71.76, 84.1]` |
| `shape_counting` | 119/166 | 71.69% | `[64.4, 77.99]` |
| `table_lookup` | 123/162 | 75.93% | `[68.79, 81.86]` |

## 2. Impact of Difficulty Scaling (`easy` → `medium` → `hard`)
- **Easy:** `89.0%` → **Medium:** `84.67%` → **Hard:** `64.23%` (Total degradation: **-24.77%**)

| Difficulty Tier | Passed / Total | Accuracy | 95% Wilson CI |
| :--- | :---: | :---: | :---: |
| `easy` | 89/100 | 89.0% | `[81.37, 93.75]` |
| `medium` | 127/150 | 84.67% | `[78.04, 89.56]` |
| `hard` | 158/246 | 64.23% | `[58.06, 69.96]` |

## 3. Similar Element Confusion, Occlusion & Clutter Effects
- **Color Distractor Confusion:** Distinct-color scenes achieved **81.61%** vs. **60.76%** when similar color pairs (`red`/`crimson`, `blue`/`navy`, `green`/`teal`) co-occurred (**-20.85%** drop).
- **Occlusion Degradation:** Non-overlapping scenes (`0%` occlusion) achieved **78.05%** vs. **69.6%** on controlled/partial occlusion scenes (**-8.45%** drop).
- **High-Density Clutter (`>= 15` objects):** Accuracy dropped to **62.89%** under dense multi-object clutter.

## 4. Representative Failure Examples
### `task_0002_easy` (`shape_counting` | `easy`)
- **Image:** `generated_tasks/task_0002_easy_shapes.png`
- **Question:** How many yellow circles are visible in the image? Answer with only an integer.
- **Ground Truth:** `3` | **Model Output:** `{"answer": 2}` (Normalized: `2`)
- **Failure Category:** `Wrong answer value`
- **Visual Context:** Condition: Level 1 - Clear objects (non-overlapping); Objects rendered: 9; Max occlusion: 0.0%; Similar-color distractors: False

### `task_0003_easy` (`table_lookup` | `easy`)
- **Image:** `generated_tasks/task_0003_easy_table.png`
- **Question:** What is the Units value for SKU-801? Answer with only an integer.
- **Ground Truth:** `53` | **Model Output:** `{"answer": 51}` (Normalized: `51`)
- **Failure Category:** `Wrong answer value`
- **Visual Context:** Rows: 4; Target: SKU-801 -> Units

### `task_0005_easy` (`shape_counting` | `easy`)
- **Image:** `generated_tasks/task_0005_easy_shapes.png`
- **Question:** How many blue circles are visible in the image? Answer with only an integer.
- **Ground Truth:** `2` | **Model Output:** `{"answer": 0}` (Normalized: `0`)
- **Failure Category:** `Wrong answer value`
- **Visual Context:** Condition: Level 1 - Clear objects (non-overlapping); Objects rendered: 8; Max occlusion: 0.0%; Similar-color distractors: False

### `task_0007_easy` (`bar_chart` | `easy`)
- **Image:** `generated_tasks/task_0007_easy_bar.png`
- **Question:** Which category has the lowest bar value? Answer with only the category name.
- **Ground Truth:** `Delta` | **Model Output:** `{"answer": "Zeta"}` (Normalized: `zeta`)
- **Failure Category:** `Wrong answer value`
- **Visual Context:** Values: [45, 55, 15, 65]; Labels: ['Zeta', 'Epsilon', 'Delta', 'Alpha']

### `task_0009_easy` (`table_lookup` | `easy`)
- **Image:** `generated_tasks/task_0009_easy_table.png`
- **Question:** What is the Price value for SKU-294? Answer with only an integer.
- **Ground Truth:** `27` | **Model Output:** `{"answer": 26}` (Normalized: `26`)
- **Failure Category:** `Wrong answer value`
- **Visual Context:** Rows: 4; Target: SKU-294 -> Price

### `task_0113_medium` (`bar_chart` | `medium`)
- **Image:** `generated_tasks/task_0113_medium_bar.png`
- **Question:** Which category has the highest bar value? Answer with only the category name.
- **Ground Truth:** `Eta` | **Model Output:** `{"answer": "Delta"}` (Normalized: `delta`)
- **Failure Category:** `Wrong answer value`
- **Visual Context:** Values: [64, 32, 44, 40, 60, 68]; Labels: ['Theta', 'Delta', 'Zeta', 'Iota', 'Gamma', 'Eta']
