# Section 2 – Part 1: User-Based Collaborative Filtering

## Requirements implemented

This folder implements the three cases on pages 6–7 of the assignment:

1. Compare raw cosine, mean-centered cosine, and Pearson for the same 30 target users; retain the top 10 positive neighbors; compare rankings; produce predictions and MAE/RMSE/coverage.
2. Apply significance weighting for beta values 5, 10, 20, and 40; compare neighbor replacement and predictions; select beta using validation data; inspect negative and undefined similarities.
3. Evaluate neighborhood sizes 5, 10, 20, and 40 using the validation-selected beta for each similarity method; compare errors and coverage and identify users whose errors increase.

## Similarity definitions

- **Raw cosine:** cosine similarity between the two users' rating vectors restricted to co-rated items.
- **Mean-centered cosine:** subtract each user's mean rating over their full training history, then calculate cosine over the co-rated items.
- **Pearson:** calculate correlation after subtracting each user's mean on the pair's co-rated items.

A similarity is undefined when there are no co-rated items or when a centered vector has zero variance/norm. Undefined values are retained as missing values, not replaced by zero. Only positive similarities are eligible for prediction neighbors. Negative similarities remain in the similarity output for analysis.

## Discount formula

The assignment gives beta thresholds but does not print the equation on pages 6–8. This implementation uses the standard significance-weighting threshold form:

`DS(u,v) = sim(u,v) * min(n(u,v) / beta, 1)`

where `n(u,v)` is the number of co-rated items. Therefore, pairs with fewer than beta common items are discounted, while pairs with at least beta common items keep their original similarity.

## Prediction equation

For target user `u` and item `i`, using the top `k` positive-similarity neighbors who rated item `i`:

`prediction(u,i) = mean(u) + sum(sim(u,v) * (rating(v,i) - mean(v))) / sum(abs(sim(u,v)))`

Predictions are clipped to the valid MovieLens rating range [1, 5]. The same training data and target users are used for all methods. Beta and neighborhood-size choices are made using validation data; test results are reported after those choices.

## Run

From the project root in VS Code terminal:

```powershell
python section2_neighborhood_cf/user_based_cf/user_based_cf_analysis.py
python section2_neighborhood_cf/user_based_cf/build_section2_part1_evidence.py
```

## Output files

All outputs are saved under `results/section2_part1/`:

- `all_user_similarities.csv`: all target–candidate neighbor similarities and overlap counts.
- `top10_neighbors_by_similarity.csv`, `neighbor_ranking_changes.csv`: top-10 neighbors and ranking changes.
- `case1_validation_metrics.csv`, `case1_test_metrics.csv`, `case1_test_predictions.csv`: baseline comparisons.
- `case2_discount_validation_metrics.csv`, `case2_discount_test_metrics.csv`, `case2_discount_test_predictions.csv`: discounting results.
- `case2_neighbor_replacement.csv`, `best_beta_by_validation.csv`: neighbor stability and selected beta.
- `case3_neighborhood_validation_metrics.csv`, `case3_neighborhood_test_metrics.csv`, `case3_neighborhood_test_predictions.csv`: neighborhood-size study.
- `users_affected_by_neighborhood_size.csv`: per-user error changes.
- `similarity_ranking_numeric_examples.csv`, `target_2251_top10_method_comparison.csv`: numeric ranking examples.
- `discount_improved_and_worsened_examples.csv`: examples of improved and worsened predictions.
- `similarity_sign_and_undefined_summary.csv`: negative, positive, zero, and undefined counts.
- `discussion_questions.txt`: draft answers to Q2.1–Q2.8 with observed examples.

## Interpretation caution

The test set is used for final evaluation and diagnostic examples only. It must not be used to select beta or k. Validation data selects beta and the neighborhood-size recommendation.
