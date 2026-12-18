"""Shared, reproducible utilities for AIE425 Section 3.

Group: AIE425 Assignment Group 5
Section 3 owners: Farah Abdelaziz (223102501), Jana Mohamed (223103134),
Ali Osama (223105550)
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT / "results" / "shared"
S2_USER = ROOT / "results" / "section2_part1"
S2_ITEM = ROOT / "results" / "section2_part2"
OUT = ROOT / "results" / "section3"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "section2_neighborhood_cf" / "user_based"))
import user_based_cf_analysis as ub  # Same equations and prediction implementation as Section 2.

SEED = 425
K_VALUES = [5, 10, 15, 20, 30, 50]
BOUNDARY_EXTERNAL_LIMIT = 5


def load_inputs():
    train = pd.read_csv(SHARED / "train_ratings.csv")
    validation = pd.read_csv(SHARED / "validation_ratings.csv")
    test = pd.read_csv(SHARED / "test_ratings.csv")
    targets = pd.read_csv(SHARED / "target_users.csv")
    similarities = pd.read_csv(S2_USER / "all_user_similarities.csv")
    best_config = pd.read_csv(S2_USER / "best_neighborhood_size_by_validation.csv")
    best = best_config.sort_values(
        ["CoveragePercent", "MAE", "RMSE"], ascending=[False, True, True]
    ).iloc[0]
    method = str(best["Method"])
    beta = int(best["Beta"])
    k = int(best["K"])
    user_items, user_ratings, user_means = ub.build_user_data(train)
    item_raters = ub.build_item_raters(user_items, user_ratings)
    return {
        "train": train, "validation": validation, "test": test,
        "targets": targets, "target_ids": set(targets.UserID.astype(int)),
        "similarities": similarities, "method": method, "beta": beta, "k": k,
        "user_items": user_items, "user_ratings": user_ratings,
        "user_means": user_means, "item_raters": item_raters,
    }


def build_similarity_scores(similarities, method, beta):
    """Return target -> neighbor -> (discounted similarity, common-item count)."""
    table = ub.get_neighbor_table(similarities, method, beta)
    result = {}
    for target_id, group in table.groupby("TargetUserID", sort=False):
        result[int(target_id)] = {
            int(row.NeighborUserID): (float(row.Similarity), int(row.CommonItems))
            for row in group.itertuples(index=False)
        }
    return result, table


def compute_strict_cluster_scores(target_ids, labels, user_items, user_ratings,
                                  user_means, beta):
    """Compute mean-centered-cosine similarities only within each target's cluster."""
    result = {}
    rows = []
    all_users = sorted(user_items)
    comparisons = 0
    for target_id in sorted(target_ids):
        target_label = int(labels[target_id])
        candidates = [u for u in all_users if u != target_id and int(labels[u]) == target_label]
        scores = {}
        for neighbor_id in candidates:
            common, _, centered, _ = ub.similarity_for_pair(
                int(target_id), int(neighbor_id), user_items, user_ratings, user_means
            )
            comparisons += 1
            if common == 0 or not np.isfinite(centered) or centered <= 0:
                continue
            discounted = float(centered * min(common / beta, 1.0))
            if discounted <= 0:
                continue
            scores[int(neighbor_id)] = (discounted, int(common))
            rows.append({
                "TargetUserID": int(target_id), "NeighborUserID": int(neighbor_id),
                "ClusterID": target_label, "CommonItems": int(common),
                "MeanCenteredCosine": float(centered),
                "DiscountedSimilarity": discounted,
            })
        result[int(target_id)] = scores
    return result, pd.DataFrame(rows), comparisons


def predict_test_pairs(split, target_ids, score_map, item_raters, user_means,
                        k, strategy, cluster_labels=None):
    requested = split[split.UserID.isin(target_ids)].copy()
    records = []
    for row in requested.itertuples(index=False):
        user_id = int(row.UserID)
        movie_id = int(row.MovieID)
        pred, used = ub.predict_one(
            user_id, movie_id, score_map.get(user_id, {}),
            item_raters, user_means, k
        )
        rec = {
            "UserID": user_id, "MovieID": movie_id,
            "ActualRating": float(row.Rating), "PredictedRating": pred,
            "NeighborsUsed": int(used), "Strategy": strategy,
        }
        if cluster_labels is not None:
            rec["ClusterID"] = int(cluster_labels[user_id])
        records.append(rec)
    return pd.DataFrame(records)


def summarize_predictions(predictions, label):
    valid = predictions.dropna(subset=["PredictedRating"])
    errors = valid.ActualRating - valid.PredictedRating
    requested = len(predictions)
    predicted = len(valid)
    return {
        "Method": label, "Requested": requested, "Predicted": predicted,
        "MAE": float(np.mean(np.abs(errors))) if predicted else np.nan,
        "RMSE": float(np.sqrt(np.mean(errors ** 2))) if predicted else np.nan,
        "CoveragePercent": 100.0 * predicted / requested if requested else 0.0,
    }


def per_user_metrics(predictions, label):
    rows = []
    for user_id, group in predictions.groupby("UserID"):
        valid = group.dropna(subset=["PredictedRating"])
        errors = valid.ActualRating - valid.PredictedRating
        rows.append({
            "UserID": int(user_id), "Method": label,
            "Requested": len(group), "Predicted": len(valid),
            "MAE": float(np.mean(np.abs(errors))) if len(valid) else np.nan,
            "RMSE": float(np.sqrt(np.mean(errors ** 2))) if len(valid) else np.nan,
            "CoveragePercent": 100.0 * len(valid) / len(group) if len(group) else 0.0,
        })
    return pd.DataFrame(rows)


def read_selected_items():
    path = S2_ITEM / "selected_20_target_items.csv"
    return pd.read_csv(path)
