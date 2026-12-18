# AIE425 Assignment Group 5 | Ali Osama (223105550), Jana Mohamed (223103134), Farah Abdelaziz (223102501)
"""Measure Section 2 user-based and item-based runtime on the shared data.

Times are wall-clock measurements on the machine running this script. They are
not theoretical complexity estimates and will vary with hardware and load.
"""
from pathlib import Path
import sys
import time
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT / "results" / "shared"
OUT = ROOT / "results" / "section2_cost"
OUT.mkdir(parents=True, exist_ok=True)


def timed(label, fn, rows, notes=""):
    start = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - start
    frame_bytes = int(result.memory_usage(index=True, deep=True).sum()) if isinstance(result, pd.DataFrame) else None
    return result, {
        "Stage": label,
        "WallClockSeconds": elapsed,
        "OutputRows": rows(result),
        "OutputDataFrameBytes": frame_bytes,
        "Notes": notes,
    }


def main():
    train = pd.read_csv(SHARED / "train_ratings.csv")
    validation = pd.read_csv(SHARED / "validation_ratings.csv")
    test = pd.read_csv(SHARED / "test_ratings.csv")
    targets = pd.read_csv(SHARED / "target_users.csv")
    target_ids = set(targets.UserID.astype(int))
    records = []

    # User-Based CF: time user-data preparation, pairwise similarities, and prediction.
    sys.path.insert(0, str(ROOT / "section2_neighborhood_cf" / "user_based"))
    import user_based_cf_analysis as ub
    data, row = timed("User-based: build user histories", lambda: ub.build_user_data(train),
                      lambda x: len(x[0]), "Training user histories")
    user_items, user_ratings, user_means = data
    records.append(row)
    similarities, row = timed(
        "User-based: target-neighbor similarities",
        lambda: ub.calculate_similarity_table(targets, user_items, user_ratings, user_means),
        lambda x: len(x), f"{len(target_ids)} target users against eligible training users")
    records.append(row)
    best_user_candidates = pd.read_csv(
        ROOT / "results" / "section2_part1" / "best_neighborhood_size_by_validation.csv"
    )
    best_user = best_user_candidates.sort_values(
        ["CoveragePercent", "MAE", "RMSE"], ascending=[False, True, True]
    ).iloc[0]
    user_method = str(best_user["Method"])
    user_beta = int(best_user["Beta"])
    user_k = int(best_user["K"])
    _, row = timed(
        "User-based: test prediction/evaluation",
        lambda: ub.evaluate(test, similarities, user_items, user_ratings, user_means,
                            user_method, beta=user_beta, k=user_k, split_name="CostBenchmark"),
        lambda x: len(x[1]), f"{user_method}, beta={user_beta}, k={user_k}")
    records.append(row)

    # Item-Based CF: time matrix construction, target-item similarities, and test evaluation.
    sys.path.insert(0, str(ROOT / "section2_neighborhood_cf" / "item_based"))
    import item_based_cf_analysis as ib
    matrices, row = timed("Item-based: build sparse matrices",
                          lambda: ib.build_matrices(train), lambda x: len(x[1]),
                          "Sparse user-item rating and centered matrices")
    users, items, user_to_row, item_to_col, means, R, P, C, C2 = matrices
    records.append(row)
    selected, counts = ib.select_target_items(train, validation, test, items, target_ids)
    item_sims, row = timed(
        "Item-based: adjusted-cosine similarities",
        lambda: ib.calculate_item_similarities(selected, items, item_to_col, P, C, C2),
        lambda x: len(x), f"{len(selected)} target items against {len(items)} candidate items")
    records.append(row)
    item_validation = pd.read_csv(ROOT / "results" / "section2_part2" / "item_based_validation_metrics_by_beta.csv")
    best_item = item_validation.sort_values(
        ["CoveragePercent", "MAE", "RMSE"], ascending=[False, True, True]
    ).iloc[0]
    item_beta = int(best_item["Beta"])
    top = ib.top_neighbors(item_sims, beta=item_beta)
    rating_lookup = {int(u): dict(zip(g.MovieID.astype(int), g.Rating.astype(float)))
                     for u, g in train.groupby("UserID")}
    _, row = timed(
        "Item-based: test prediction/evaluation",
        lambda: ib.evaluate(test, selected, top, rating_lookup, means,
                            "CostBenchmark", item_beta, target_ids),
        lambda x: len(x[1]), f"Adjusted cosine, beta={item_beta}, top-10 similar items")
    records.append(row)

    df = pd.DataFrame(records)
    df.to_csv(OUT / "measured_runtime_comparison.csv", index=False)
    summary = pd.DataFrame([
        {"Quantity": "Training ratings", "Value": len(train)},
        {"Quantity": "Validation ratings", "Value": len(validation)},
        {"Quantity": "Test ratings", "Value": len(test)},
        {"Quantity": "Target users", "Value": len(target_ids)},
        {"Quantity": "Training users", "Value": train.UserID.nunique()},
        {"Quantity": "Training items", "Value": train.MovieID.nunique()},
        {"Quantity": "User-based target-neighbor comparisons", "Value": len(similarities)},
        {"Quantity": "Item-based target-item candidate comparisons", "Value": len(item_sims)},
    ])
    summary.to_csv(OUT / "benchmark_problem_size.csv", index=False)
    print("SECTION 2 COST BENCHMARK COMPLETE")
    print(df.to_string(index=False))
    print("Problem size:\n", summary.to_string(index=False))
    print("Saved to:", OUT)


if __name__ == "__main__":
    main()
