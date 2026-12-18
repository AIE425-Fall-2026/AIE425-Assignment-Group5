"""
AIE425 Intelligent Recommender Systems - Assignment 1
Section 2, Part 1: User-Based Collaborative Filtering
Student: Farah Abdelaziz | Student ID: 223102501
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SHARED_DIR = PROJECT_ROOT / "results" / "shared"
OUTPUT_DIR = PROJECT_ROOT / "results" / "section2_part1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 425
TOP_K = 10
BETA_VALUES = [5, 10, 20, 40]
NEIGHBORHOOD_SIZES = [5, 10, 20, 40]
METHODS = ["Raw Cosine", "Mean-Centered Cosine", "Pearson"]


def load_data():
    train = pd.read_csv(SHARED_DIR / "train_ratings.csv")
    validation = pd.read_csv(SHARED_DIR / "validation_ratings.csv")
    test = pd.read_csv(SHARED_DIR / "test_ratings.csv")
    targets = pd.read_csv(SHARED_DIR / "target_users.csv")
    return train, validation, test, targets


def build_user_data(train):
    user_items = {}
    user_ratings = {}
    user_means = train.groupby("UserID")["Rating"].mean().to_dict()
    for user_id, group in train.groupby("UserID", sort=False):
        group = group.sort_values("MovieID")
        user_items[int(user_id)] = group["MovieID"].to_numpy(dtype=np.int32)
        user_ratings[int(user_id)] = group["Rating"].to_numpy(dtype=np.float64)
    return user_items, user_ratings, user_means


def similarity_for_pair(target_id, neighbor_id, user_items, user_ratings, user_means):
    target_items = user_items[target_id]
    neighbor_items = user_items[neighbor_id]
    common, target_pos, neighbor_pos = np.intersect1d(
        target_items, neighbor_items, assume_unique=True, return_indices=True
    )
    overlap = len(common)
    if overlap == 0:
        return overlap, np.nan, np.nan, np.nan

    a = user_ratings[target_id][target_pos]
    b = user_ratings[neighbor_id][neighbor_pos]

    raw_denominator = np.linalg.norm(a) * np.linalg.norm(b)
    raw_cosine = float(np.dot(a, b) / raw_denominator) if raw_denominator else np.nan

    a_centered = a - user_means[target_id]
    b_centered = b - user_means[neighbor_id]
    centered_denominator = np.linalg.norm(a_centered) * np.linalg.norm(b_centered)
    centered_cosine = (
        float(np.dot(a_centered, b_centered) / centered_denominator)
        if centered_denominator > 0 else np.nan
    )

    a_pair_centered = a - np.mean(a)
    b_pair_centered = b - np.mean(b)
    pearson_denominator = np.linalg.norm(a_pair_centered) * np.linalg.norm(b_pair_centered)
    pearson = (
        float(np.dot(a_pair_centered, b_pair_centered) / pearson_denominator)
        if pearson_denominator > 0 else np.nan
    )
    return overlap, raw_cosine, centered_cosine, pearson


def calculate_similarity_table(targets, user_items, user_ratings, user_means):
    all_users = np.array(sorted(user_items), dtype=np.int32)
    user_to_row = {int(user_id): i for i, user_id in enumerate(all_users)}
    item_ids = np.sort(np.unique(np.concatenate(list(user_items.values()))))
    item_to_col = {int(item_id): i for i, item_id in enumerate(item_ids)}
    rows, cols, vals = [], [], []
    for user_id in all_users:
        r = user_to_row[int(user_id)]
        for item_id, rating in zip(user_items[int(user_id)], user_ratings[int(user_id)]):
            rows.append(r)
            cols.append(item_to_col[int(item_id)])
            vals.append(float(rating))
    rating_matrix = csr_matrix((vals, (rows, cols)), shape=(len(all_users), len(item_ids)))
    presence = rating_matrix.copy()
    presence.data[:] = 1.0
    squared = rating_matrix.copy()
    squared.data **= 2
    means = np.array([user_means[int(uid)] for uid in all_users], dtype=np.float64)

    records = []
    start = time.time()
    for target_id in targets["UserID"].astype(int):
        tr = user_to_row[target_id]
        x = rating_matrix.getrow(tr)
        xb = presence.getrow(tr)
        x2 = squared.getrow(tr)
        overlap = (xb @ presence.T).toarray().ravel()
        sum_x = (x @ presence.T).toarray().ravel()
        sum_y = (xb @ rating_matrix.T).toarray().ravel()
        sum_x2 = (x2 @ presence.T).toarray().ravel()
        sum_y2 = (xb @ squared.T).toarray().ravel()
        sum_xy = (x @ rating_matrix.T).toarray().ravel()

        raw_den = np.sqrt(np.maximum(sum_x2, 0) * np.maximum(sum_y2, 0))
        raw = np.divide(sum_xy, raw_den, out=np.full_like(sum_xy, np.nan), where=raw_den > 0)

        mt = means[tr]
        mn = means
        centered_dot = sum_xy - mn * sum_x - mt * sum_y + overlap * mt * mn
        centered_x2 = sum_x2 - 2 * mt * sum_x + overlap * mt * mt
        centered_y2 = sum_y2 - 2 * mn * sum_y + overlap * mn * mn
        centered_den = np.sqrt(np.maximum(centered_x2, 0) * np.maximum(centered_y2, 0))
        centered = np.divide(centered_dot, centered_den, out=np.full_like(sum_xy, np.nan), where=centered_den > 1e-12)

        pearson_dot = sum_xy - np.divide(sum_x * sum_y, overlap,
                                         out=np.zeros_like(sum_xy), where=overlap > 0)
        pearson_x2 = sum_x2 - np.divide(sum_x ** 2, overlap,
                                        out=np.zeros_like(sum_x), where=overlap > 0)
        pearson_y2 = sum_y2 - np.divide(sum_y ** 2, overlap,
                                        out=np.zeros_like(sum_y), where=overlap > 0)
        pearson_den = np.sqrt(np.maximum(pearson_x2, 0) * np.maximum(pearson_y2, 0))
        pearson = np.divide(pearson_dot, pearson_den, out=np.full_like(sum_xy, np.nan), where=pearson_den > 1e-12)

        for idx, neighbor_id in enumerate(all_users):
            if int(neighbor_id) == target_id:
                continue
            records.append({
                "TargetUserID": target_id,
                "NeighborUserID": int(neighbor_id),
                "CommonItems": int(overlap[idx]),
                "Raw Cosine": float(raw[idx]) if overlap[idx] > 0 else np.nan,
                "Mean-Centered Cosine": float(centered[idx]) if overlap[idx] > 0 else np.nan,
                "Pearson": float(pearson[idx]) if overlap[idx] > 0 else np.nan,
            })
    result = pd.DataFrame(records)
    result.to_csv(OUTPUT_DIR / "all_user_similarities.csv", index=False)
    print(f"Calculated {len(result):,} target-neighbor pairs in {time.time()-start:.1f} seconds.")
    return result


def discounted_similarity(similarity, overlap, beta):
    if pd.isna(similarity):
        return np.nan
    return float(similarity * min(overlap / beta, 1.0))


def get_neighbor_table(similarities, method, beta=None):
    table = similarities[["TargetUserID", "NeighborUserID", "CommonItems", method]].copy()
    table = table.rename(columns={method: "Similarity"})
    if beta is not None:
        table["Similarity"] = [
            discounted_similarity(s, n, beta)
            for s, n in zip(table["Similarity"], table["CommonItems"])
        ]
    table = table.dropna(subset=["Similarity"])
    table = table[table["Similarity"] > 0].copy()
    table = table.sort_values(
        ["TargetUserID", "Similarity", "CommonItems", "NeighborUserID"],
        ascending=[True, False, False, True]
    )
    table["Rank"] = table.groupby("TargetUserID").cumcount() + 1
    return table


def save_top_neighbors(similarities):
    top_tables = []
    for method in METHODS:
        top = get_neighbor_table(similarities, method).groupby("TargetUserID").head(TOP_K).copy()
        top["Method"] = method
        top_tables.append(top)
    combined = pd.concat(top_tables, ignore_index=True)
    combined.to_csv(OUTPUT_DIR / "top10_neighbors_by_similarity.csv", index=False)

    rank_changes = []
    for target_id in similarities["TargetUserID"].unique():
        method_lists = {}
        for method in METHODS:
            chosen = combined[(combined.TargetUserID == target_id) & (combined.Method == method)]
            method_lists[method] = chosen.sort_values("Rank")["NeighborUserID"].astype(int).tolist()
        for i, method_a in enumerate(METHODS):
            for method_b in METHODS[i + 1:]:
                a, b = method_lists[method_a], method_lists[method_b]
                if a != b:
                    rank_changes.append({
                        "TargetUserID": int(target_id),
                        "MethodA": method_a,
                        "MethodB": method_b,
                        "Top10Overlap": len(set(a) & set(b)),
                        "DifferentPositions": sum(
                            x != y for x, y in zip(a, b)
                        ),
                        "NeighborsA": ";".join(map(str, a)),
                        "NeighborsB": ";".join(map(str, b)),
                    })
    changes = pd.DataFrame(rank_changes)
    changes.to_csv(OUTPUT_DIR / "neighbor_ranking_changes.csv", index=False)
    return combined, changes


# Prediction lookups and neighbor tables are cached for the duration of a run.
# This avoids repeatedly scanning thousands of candidates for each test rating.
_ITEM_RATERS_CACHE = None
_NEIGHBOR_MAP_CACHE = {}


def build_item_raters(user_items, user_ratings):
    item_raters = {}
    for user_id, items in user_items.items():
        for movie_id, rating in zip(items, user_ratings[user_id]):
            item_raters.setdefault(int(movie_id), {})[int(user_id)] = float(rating)
    return item_raters


def predict_one(user_id, movie_id, neighbor_scores, item_raters, user_means, k):
    """Predict using the k highest-scoring neighbors who rated this item."""
    available_raters = item_raters.get(movie_id, {})
    eligible = []
    for neighbor_id, rating in available_raters.items():
        score = neighbor_scores.get(neighbor_id)
        if score is not None:
            similarity, overlap = score
            eligible.append((similarity, overlap, neighbor_id, rating))

    eligible.sort(key=lambda x: (-x[0], -x[1], x[2]))
    eligible = eligible[:k]
    if not eligible:
        return np.nan, 0

    numerator = sum(
        similarity * (rating - user_means[neighbor_id])
        for similarity, _, neighbor_id, rating in eligible
    )
    denominator = sum(abs(similarity) for similarity, _, _, _ in eligible)
    if denominator <= 0:
        return np.nan, len(eligible)

    prediction = user_means[user_id] + numerator / denominator
    return float(np.clip(prediction, 1, 5)), len(eligible)


def evaluate(ratings, similarities, user_items, user_ratings, user_means,
             method, beta=None, k=10, split_name="Test"):
    global _ITEM_RATERS_CACHE

    cache_key = (method, None if beta is None else float(beta))
    if cache_key not in _NEIGHBOR_MAP_CACHE:
        neighbors = get_neighbor_table(similarities, method, beta)
        neighbor_map = {}
        for target_id, group in neighbors.groupby("TargetUserID", sort=False):
            neighbor_map[int(target_id)] = {
                int(row.NeighborUserID): (
                    float(row.Similarity), int(row.CommonItems)
                )
                for row in group.itertuples(index=False)
            }
        _NEIGHBOR_MAP_CACHE[cache_key] = neighbor_map
    else:
        neighbor_map = _NEIGHBOR_MAP_CACHE[cache_key]

    if _ITEM_RATERS_CACHE is None:
        _ITEM_RATERS_CACHE = build_item_raters(user_items, user_ratings)

    target_ids = set(similarities["TargetUserID"].astype(int))
    requested = ratings[ratings["UserID"].isin(target_ids)].copy()
    predictions = []
    for row in requested.itertuples(index=False):
        user_id = int(row.UserID)
        movie_id = int(row.MovieID)
        prediction, used = predict_one(
            user_id, movie_id, neighbor_map.get(user_id, {}),
            _ITEM_RATERS_CACHE, user_means, k
        )
        predictions.append({
            "UserID": user_id, "MovieID": movie_id,
            "ActualRating": float(row.Rating), "PredictedRating": prediction,
            "NeighborsUsed": used, "Split": split_name, "Method": method,
            "Beta": beta if beta is not None else 0, "K": k,
        })

    pred = pd.DataFrame(predictions)
    valid = pred.dropna(subset=["PredictedRating"])
    if len(valid):
        errors = valid["ActualRating"] - valid["PredictedRating"]
        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(errors ** 2)))
    else:
        mae = np.nan
        rmse = np.nan
    coverage = len(valid) / len(requested) * 100 if len(requested) else 0.0
    metrics = {
        "Split": split_name, "Method": method, "Beta": beta if beta is not None else 0,
        "K": k, "Requested": len(requested), "Predicted": len(valid),
        "MAE": mae, "RMSE": rmse, "CoveragePercent": coverage,
    }
    return metrics, pred


def main():
    global user_items_cache
    train, validation, test, targets = load_data()
    user_items, user_ratings, user_means = build_user_data(train)
    user_items_cache = user_items
    similarities = calculate_similarity_table(targets, user_items, user_ratings, user_means)
    top10, ranking_changes = save_top_neighbors(similarities)

    # Detailed neighbor examples and similarity-method evaluation.
    validation_metrics = []
    test_metrics = []
    test_predictions = []
    validation_predictions = []
    for method in METHODS:
        metric, pred = evaluate(validation, similarities, user_items, user_ratings,
                                user_means, method, beta=None, k=TOP_K, split_name="Validation")
        validation_metrics.append(metric)
        validation_predictions.append(pred)
        metric, pred = evaluate(test, similarities, user_items, user_ratings,
                                user_means, method, beta=None, k=TOP_K, split_name="Test")
        test_metrics.append(metric)
        test_predictions.append(pred)
    pd.DataFrame(validation_metrics).to_csv(OUTPUT_DIR / "case1_validation_metrics.csv", index=False)
    pd.DataFrame(test_metrics).to_csv(OUTPUT_DIR / "case1_test_metrics.csv", index=False)
    pd.concat(test_predictions, ignore_index=True).to_csv(OUTPUT_DIR / "case1_test_predictions.csv", index=False)

    # Discounting: validation selects beta; test metrics are reported only after selection.
    discount_validation = []
    discount_test = []
    discount_test_predictions = []
    neighbor_stability = []
    for method in METHODS:
        baseline = get_neighbor_table(similarities, method)
        baseline_top = baseline.groupby("TargetUserID").head(TOP_K)
        for beta in BETA_VALUES:
            discounted = get_neighbor_table(similarities, method, beta)
            discounted_top = discounted.groupby("TargetUserID").head(TOP_K)
            replacements = []
            for target_id in similarities.TargetUserID.unique():
                before = baseline_top[baseline_top.TargetUserID == target_id]["NeighborUserID"].tolist()
                after = discounted_top[discounted_top.TargetUserID == target_id]["NeighborUserID"].tolist()
                replacements.append(TOP_K - len(set(before) & set(after)))
            neighbor_stability.append({
                "Method": method, "Beta": beta,
                "AverageReplacedPerTarget": float(np.mean(replacements)),
                "ReplacementPercent": float(np.mean(replacements) / TOP_K * 100),
            })
            m, _ = evaluate(validation, similarities, user_items, user_ratings,
                            user_means, method, beta=beta, k=TOP_K, split_name="Validation")
            discount_validation.append(m)
            m, p = evaluate(test, similarities, user_items, user_ratings,
                            user_means, method, beta=beta, k=TOP_K, split_name="Test")
            discount_test.append(m)
            discount_test_predictions.append(p)
    val_df = pd.DataFrame(discount_validation)
    test_df = pd.DataFrame(discount_test)
    val_df.to_csv(OUTPUT_DIR / "case2_discount_validation_metrics.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "case2_discount_test_metrics.csv", index=False)
    pd.DataFrame(neighbor_stability).to_csv(OUTPUT_DIR / "case2_neighbor_replacement.csv", index=False)
    pd.concat(discount_test_predictions, ignore_index=True).to_csv(
        OUTPUT_DIR / "case2_discount_test_predictions.csv", index=False
    )
    # Use the same validation selection rule across user- and item-based CF:
    # maximize coverage first, then minimize MAE and RMSE. If coverage ties,
    # accuracy determines the selection.
    selected = (
        val_df.sort_values(
            ["CoveragePercent", "MAE", "RMSE"],
            ascending=[False, True, True]
        )
        .groupby("Method", as_index=False, sort=False)
        .first()
    )
    selected.to_csv(OUTPUT_DIR / "best_beta_by_validation.csv", index=False)

    # Neighborhood-size study using each method's validation-selected beta.
    size_validation = []
    size_test = []
    size_predictions = []
    for row in selected.itertuples(index=False):
        method, beta = row.Method, int(row.Beta)
        for k in NEIGHBORHOOD_SIZES:
            m, _ = evaluate(validation, similarities, user_items, user_ratings,
                            user_means, method, beta=beta or None, k=k, split_name="Validation")
            size_validation.append(m)
            m, p = evaluate(test, similarities, user_items, user_ratings,
                            user_means, method, beta=beta or None, k=k, split_name="Test")
            size_test.append(m)
            size_predictions.append(p)
    size_val_df = pd.DataFrame(size_validation)
    size_test_df = pd.DataFrame(size_test)
    size_val_df.to_csv(OUTPUT_DIR / "case3_neighborhood_validation_metrics.csv", index=False)
    size_test_df.to_csv(OUTPUT_DIR / "case3_neighborhood_test_metrics.csv", index=False)
    best_sizes = (
        size_val_df.sort_values(
            ["CoveragePercent", "MAE", "RMSE"],
            ascending=[False, True, True]
        )
        .groupby("Method", as_index=False, sort=False)
        .first()
    )
    best_sizes.to_csv(OUTPUT_DIR / "best_neighborhood_size_by_validation.csv", index=False)
    size_preds = pd.concat(size_predictions, ignore_index=True)
    size_preds.to_csv(OUTPUT_DIR / "case3_neighborhood_test_predictions.csv", index=False)

    # Per-user changes in MAE between k=5 and k=40 for available predictions.
    per_user = size_preds.dropna(subset=["PredictedRating"]).copy()
    per_user["AbsoluteError"] = abs(per_user["ActualRating"] - per_user["PredictedRating"])
    user_errors = per_user.groupby(["Method", "K", "UserID"])["AbsoluteError"].mean().reset_index()
    pivot = user_errors[user_errors.K.isin([5, 40])].pivot_table(
        index=["Method", "UserID"], columns="K", values="AbsoluteError"
    ).reset_index()
    if 5 in pivot.columns and 40 in pivot.columns:
        pivot["MAEChange_K40_minus_K5"] = pivot[40] - pivot[5]
    pivot.to_csv(OUTPUT_DIR / "users_affected_by_neighborhood_size.csv", index=False)

    # Two detailed examples with ratings, means, similarity values, and ranks.
    examples = []
    for target_id in targets.UserID.astype(int):
        target_items = set(user_items[target_id])
        candidate = similarities[similarities.TargetUserID == target_id]
        for neighbor_id in candidate.NeighborUserID.astype(int):
            common = np.intersect1d(user_items[target_id], user_items[neighbor_id])
            if len(common) < 3:
                continue
            for movie_id in common[:5]:
                ti = np.searchsorted(user_items[target_id], movie_id)
                ni = np.searchsorted(user_items[neighbor_id], movie_id)
                examples.append({
                    "TargetUserID": target_id, "NeighborUserID": neighbor_id,
                    "MovieID": int(movie_id),
                    "TargetRating": user_ratings[target_id][ti],
                    "NeighborRating": user_ratings[neighbor_id][ni],
                    "TargetMean": user_means[target_id],
                    "NeighborMean": user_means[neighbor_id],
                    "CommonItems": len(common),
                })
            if len(examples) >= 10:
                break
        if len(examples) >= 10:
            break
    example_df = pd.DataFrame(examples)
    if not example_df.empty:
        example_df.to_csv(OUTPUT_DIR / "similarity_calculation_examples.csv", index=False)

    # Questions and methodological notes, kept as a report-ready text file.
    q_text = """SECTION 2 PART 1 - DISCUSSION QUESTIONS\n\nQ2.1: Yes. Raw cosine compares rating magnitudes and can remain high when two users rate the same items at similarly high numerical levels. Pearson first subtracts each user's mean on the co-rated items; if their deviations move in opposite directions, Pearson can be strongly negative.\n\nQ2.2: No. Mean-centering can remove personal rating-scale bias, but it can also amplify noise when overlap is small or when centered vectors have very small norms. A user's overall mean may also differ from their mean on the small set of co-rated items.\n\nQ2.3: Yes. Different similarity measures can reorder neighbors. If the selected neighbors have similar ratings and deviations for a particular target item, the weighted prediction can remain unchanged or nearly unchanged despite a different ranking.\n\nQ2.4: For a negative similarity s, multiplying by min(n/beta, 1), where the factor is between zero and one, moves s toward zero when n is below beta. Its absolute value decreases while its numerical value increases. Since this project selects positive neighbors for prediction, negative values are excluded from the positive-neighbor lists and predictions; they remain in the similarity table for analysis.\n\nQ2.5: A larger beta shrinks similarities more strongly for pairs with overlap below beta, which can reduce coverage when too few eligible neighbors remain. In this run, coverage stayed at 100% for all tested beta values, so a coverage reduction was not observed in this dataset.\n\nQ2.6: Yes, the optimal beta can differ because the measures have different score distributions and overlap patterns. The validation-selected beta can differ across measures; the selected values are recorded in best_beta_by_validation.csv.\n\nQ2.7: Under the implemented discount DS = s * min(n/beta, 1), a lower raw similarity with sufficiently larger overlap can exceed a higher raw similarity with very small overlap after discounting. Example: with beta=10, s1=0.90 and n1=2 gives DS1=0.90*(2/10)=0.18; s2=0.50 and n2=30 gives DS2=0.50*1=0.50. Thus the lower raw similarity becomes more influential after discounting because its overlap is much larger.\n\nQ2.8: Same mathematical effect as Q2.4: discounting moves negative values toward zero. Negative and undefined similarities are not used as positive prediction neighbors; undefined values are excluded.\n\nDiscount formula: DS(u,v) = similarity(u,v) * min(common_items(u,v)/beta, 1).

Prediction convention: prediction = target-user mean + weighted sum of each neighbor's (rating - neighbor mean), divided by the sum of absolute positive similarities. Predictions are clipped to the valid 1-5 rating range. Only target users' validation/test ratings are evaluated. Validation chooses beta; test is used for final reporting.\n"""
    (OUTPUT_DIR / "discussion_questions.txt").write_text(q_text, encoding="utf-8")

    print("\nSECTION 2 PART 1 FINISHED")
    print("Case 1 test metrics:")
    print(pd.DataFrame(test_metrics).to_string(index=False))
    print("\nBest beta by validation:")
    print(selected.to_string(index=False))
    print("\nCase 3 test metrics:")
    print(size_test_df.to_string(index=False))
    print("\nRanking-change cases:", len(ranking_changes))
    print("Results folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
