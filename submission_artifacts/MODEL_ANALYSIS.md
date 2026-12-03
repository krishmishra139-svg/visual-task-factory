# Model Behavioral & Error Analysis (`simulated-vision-baseline`)

- **Provider:** `simulated` | **Tasks Evaluated:** `500`
- **Overall Accuracy:** `75.4%` (95% Wilson CI: `[71.44, 78.97]`)

## 1. Visual Task Strengths & Weaknesses
- **Best Performing Domain:** `bar_chart` — **82.74%** (95% CI: `[76.31, 87.7]`)
- **Highest-Error Domain:** `shape_counting` — **68.67%** (95% CI: `[61.26, 75.24]`)

| Task Domain | Passed / Total | Accuracy | 95% Wilson CI |
| :--- | :---: | :---: | :---: |
| `bar_chart` | 139/168 | 82.74% | `[76.31, 87.7]` |
| `shape_counting` | 114/166 | 68.67% | `[61.26, 75.24]` |
| `table_lookup` | 124/166 | 74.7% | `[67.58, 80.7]` |

## 2. Impact of Difficulty Scaling (`easy` → `medium` → `hard`)
- **Easy:** `91.0%` → **Medium:** `76.0%` → **Hard:** `68.8%` (Total degradation: **-22.2%**)

| Difficulty Tier | Passed / Total | Accuracy | 95% Wilson CI |
| :--- | :---: | :---: | :---: |
| `easy` | 91/100 | 91.0% | `[83.77, 95.19]` |
| `medium` | 114/150 | 76.0% | `[68.57, 82.13]` |
| `hard` | 172/250 | 68.8% | `[62.81, 74.22]` |

## 3. Similar Element Confusion, Occlusion & Clutter Effects
- **Color Distractor Confusion:** Distinct-color scenes achieved **70.11%** vs. **67.09%** when similar color pairs (`red`/`crimson`, `blue`/`navy`, `green`/`teal`) co-occurred (**-3.02%** drop).
- **Occlusion Degradation:** Non-overlapping scenes (`0%` occlusion) achieved **82.93%** vs. **64.0%** on controlled/partial occlusion scenes (**-18.93%** drop).
- **High-Density Clutter (`>= 15` objects):** Accuracy dropped to **64.95%** under dense multi-object clutter.

## 4. Representative Failure Examples
### `task_0021_easy` (`table_lookup` | `easy`)
- **Image:** `generated_tasks/task_0021_easy_table.png`
- **Question:** What is the Price value for SKU-350? Answer with only an integer.
- **Ground Truth:** `24` | **Model Output:** `{"answer": "25"}` (Normalized: `25`)
- **Failure Category:** `Wrong answer value`
- **Visual Context:** Rows: 4; Target: SKU-350 -> Price

### `task_0029_easy` (`shape_counting` | `easy`)
- **Image:** `generated_tasks/task_0029_easy_shapes.png`
- **Question:** How many yellow triangles are visible in the image? Answer with only an integer.
- **Ground Truth:** `1` | **Model Output:** `{"answer": "2"}` (Normalized: `2`)
- **Failure Category:** `Wrong answer value`
- **Visual Context:** Condition: Level 1 - Clear objects (non-overlapping); Objects rendered: 9; Max occlusion: 0.0%; Similar-color distractors: False

### `task_0042_easy` (`table_lookup` | `easy`)
- **Image:** `generated_tasks/task_0042_easy_table.png`
- **Question:** What is the Units value for SKU-432? Answer with only an integer.
- **Ground Truth:** `19` | **Model Output:** `{"answer": "17"}` (Normalized: `17`)
- **Failure Category:** `Wrong answer value`
- **Visual Context:** Rows: 4; Target: SKU-432 -> Units

### `task_0044_easy` (`shape_counting` | `easy`)
- **Image:** `generated_tasks/task_0044_easy_shapes.png`
- **Question:** How many yellow circles are visible in the image? Answer with only an integer.
- **Ground Truth:** `3` | **Model Output:** `{"answer": "4"}` (Normalized: `4`)
- **Failure Category:** `Wrong answer value`
- **Visual Context:** Condition: Level 1 - Clear objects (non-overlapping); Objects rendered: 9; Max occlusion: 0.0%; Similar-color distractors: False

### `task_0104_medium` (`bar_chart` | `medium`)
- **Image:** `generated_tasks/task_0104_medium_bar.png`
- **Question:** Which category has the highest bar value? Answer with only the category name.
- **Ground Truth:** `Beta` | **Model Output:** `{"answer": "Alpha"}` (Normalized: `alpha`)
- **Failure Category:** `Wrong answer value`
- **Visual Context:** Values: [44, 80, 92, 60, 36, 20]; Labels: ['Kappa', 'Alpha', 'Beta', 'Theta', 'Epsilon', 'Zeta']

### `task_0128_medium` (`bar_chart` | `medium`)
- **Image:** `generated_tasks/task_0128_medium_bar.png`
- **Question:** Which category has the highest bar value? Answer with only the category name.
- **Ground Truth:** `Iota` | **Model Output:** `{"answer": "Theta"}` (Normalized: `theta`)
- **Failure Category:** `Wrong answer value`
- **Visual Context:** Values: [24, 80, 64, 68, 76, 28]; Labels: ['Delta', 'Iota', 'Alpha', 'Theta', 'Eta', 'Beta']
