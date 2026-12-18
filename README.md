# AIE425 Intelligent Recommender Systems — Assignment 1 (Group 5)

**Course:** AIE425 Intelligent Recommender Systems  
**Semester:** Fall 2026–2027  
**Assignment:** Neighborhood and Clustering-Based Collaborative Filtering Under Real-World Constraints

## Group members and responsibilities

| Member | Student ID | Assigned responsibilities |
|---|---:|---|
| Ali Osama | 223105550 | Section 1 Part 1; Section 3 Part 3 |
| Jana Mohamed | 223103134 | Section 1 Part 2; Section 3 Part 2 |
| Farah Abdelaziz | 223102501 | Section 2 Part 1; Section 3 Part 1 |
| Whole group | — | Section 2 Part 2; Section 3 Part 4; integration, formatting, quality checks, and final upload |

## Dataset

The complete MovieLens 1M dataset is included in `dataset/ml-1m/` (`ratings.dat`, `movies.dat`, `users.dat`, and the source README). Source: https://grouplens.org/datasets/movielens/1m/.

The cleaned rating file contains 1,000,209 valid explicit ratings from 6,040 users and 3,706 movies. The supplied data has no duplicate `(UserID, MovieID)` records. If duplicate records occur in another copy, `utils/prepare_dataset.py` sorts by timestamp and keeps the latest record.

## Environment and setup (Visual Studio Code)

Use Python 3.10 or later. Open this folder as the VS Code workspace, then create and activate a virtual environment in the integrated terminal:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the complete project

From the project root, run:

```bash
python run_all.py
```

The runner executes the scripts in dependency order:

1. `utils/prepare_dataset.py` — clean the dataset, create the fixed split, validate target users, and save shared CSV files.
2. `section1_statistical_analysis/part1_rating_analysis.py` — rating distribution and user behavior.
3. `section1_statistical_analysis/part2_corating_reliability.py` — co-rating, raw cosine, Jaccard, and counterexamples.
4. `section1_statistical_analysis/build_section1_diagnostic.py` — diagnostic summary and evidence for significance-weighting thresholds.
5. `section2_neighborhood_cf/user_based/user_based_cf_analysis.py` — user-based similarities, predictions, discounting, and neighborhood-size experiments.
6. The Section 2 Part 1 evidence builders — detailed ranking and prediction examples.
7. `section2_neighborhood_cf/item_based/item_based_cf_analysis.py` — item-based adjusted cosine, target-item selection, discounting, and matched comparisons.
8. `section2_neighborhood_cf/build_prediction_difference_evidence.py` — user/item prediction-difference examples.
9. `section2_neighborhood_cf/benchmark_section2_cost.py` — measured Section 2 runtime and problem-size evidence.
10. `section3_clustering_cf/run_section3.py` — K-means, neighbor preservation, boundary relaxation, complexity, and final engineering decision.
11. `report/build_integrated_report.py` — create the final PDF and editable DOCX report from the generated CSVs and figures.

You can also run an individual script, but run its prerequisites first. All project paths are resolved relative to each Python file; no machine-specific absolute paths are used.

## Experimental protocol

- Random seed: **425**.
- Test split: **20%** of valid observed ratings.
- Validation split: **20%** of the remaining 80% (16% of the full cleaned dataset).
- Training split: **64%** of the full cleaned dataset.
- Saved split sizes: 640,134 training; 160,033 validation; 200,042 test ratings.
- Target cohort: 30 users, ten per low/medium/high activity tier; each has at least 20 training and 10 test ratings.
- Validation selects similarity discount `beta` and neighborhood size `k`; test observations are reserved for final reporting.
- MAE/RMSE are computed only on successful predictions. Coverage is reported separately. Missing ratings and undefined similarities are not converted to zero.

The 20-item Section 2 Part 2 selection has **39** target-user test requests in the current saved split. This count is generated from the selected item IDs and target-user cohort; the discussion file and report use the regenerated CSV evidence. A separate common-successful-prediction comparison is also saved for the 33 pairs predicted by both user- and item-based methods.

## Main outputs

- `results/shared/` — train, validation, test, and target-user CSVs.
- `results/section1_part1/` and `results/section1_part2/` — statistics, distributions, co-rating evidence, plots, and discussion.
- `results/section2_part1/` and `results/section2_part2/` — user/item similarity results, predictions, metrics, coverage, and examples.
- `results/section2_cost/` — measured runtime and problem-size tables.
- `results/section3/` — clustering, NP@10, boundary relaxation, complexity, memory, runtime, and final comparison.
- `report/AIE425_Assignment_1_Group5_Report.pdf` — final report.
- `report/AIE425_Assignment_1_Group5_Report.docx` — editable report.

Runtime values depend on the computer and current system load. Accuracy results should reproduce when the included dataset, fixed split, target cohort, dependencies, and execution order are retained.

## AI assistance acknowledgment

AI assistance was used for code review, debugging, consistency checks, organization of experiment evidence, and report editing. The group remains responsible for the implementation, mathematical reasoning, execution, interpretation, and final submission. Each member must be able to explain and reproduce their assigned work.

