"""Section 3, Part 2 — The Missing Neighbor Problem.
Owner: Jana Mohamed | Student ID: 223103134
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
S3 = ROOT / "results" / "section3"
S3.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "section3_clustering_cf"))
from section3_common import (
    load_inputs, build_similarity_scores, predict_test_pairs,
    summarize_predictions, per_user_metrics, BOUNDARY_EXTERNAL_LIMIT
)


def score_map_from_csv(frame, score_col="DiscountedSimilarity"):
    result = {}
    for target_id, group in frame.groupby("TargetUserID", sort=False):
        result[int(target_id)] = {
            int(row.NeighborUserID): (float(getattr(row, score_col)), int(row.CommonItems))
            for row in group.itertuples(index=False)
        }
    return result


def main():
    data = load_inputs()
    labels_df = pd.read_csv(S3 / "selected_cluster_membership.csv")
    labels = dict(zip(labels_df.UserID.astype(int), labels_df.ClusterID.astype(int)))
    selected_k = int(pd.read_csv(S3 / "kmeans_quality_by_k.csv").SelectedK.iloc[0])

    global_scores, global_table = build_similarity_scores(
        data["similarities"], data["method"], data["beta"]
    )
    global_top10 = global_table.groupby("TargetUserID", sort=False).head(10).copy()
    global_top10["TargetClusterID"] = global_top10.TargetUserID.map(labels)
    global_top10["NeighborClusterID"] = global_top10.NeighborUserID.map(labels)
    global_top10["PreservedWithinCluster"] = (
        global_top10.TargetClusterID == global_top10.NeighborClusterID
    )
    global_top10.to_csv(S3 / "global_top10_neighbors_with_cluster_membership.csv", index=False)

    # Confirm that membership in the same engineered-feature cluster does not
    # imply positive Pearson preference correlation.
    global_all = data["similarities"].copy()
    global_all["TargetClusterID"] = global_all.TargetUserID.map(labels)
    global_all["NeighborClusterID"] = global_all.NeighborUserID.map(labels)
    same_cluster = global_all[global_all.TargetClusterID == global_all.NeighborClusterID].copy()
    same_cluster_negative = same_cluster[
        same_cluster.Pearson.notna() & (same_cluster.Pearson < 0)
    ].sort_values("Pearson").head(20)
    same_cluster_negative.to_csv(S3 / "same_cluster_negative_pearson_examples.csv", index=False)
    pd.DataFrame([{
        "SelectedK": selected_k,
        "SameClusterTargetNeighborPairsEvaluated": len(same_cluster),
        "SameClusterPairsWithDefinedPearson": int(same_cluster.Pearson.notna().sum()),
        "SameClusterPairsWithNegativePearson": int((same_cluster.Pearson < 0).sum()),
        "NegativePearsonShareAmongDefined": float((same_cluster.Pearson.dropna() < 0).mean()) if same_cluster.Pearson.notna().any() else np.nan,
    }]).to_csv(S3 / "same_cluster_negative_pearson_summary.csv", index=False)

    preservation_rows = []
    for target_id, group in global_top10.groupby("TargetUserID", sort=False):
        preserved = int(group.PreservedWithinCluster.sum())
        preservation_rows.append({
            "UserID": int(target_id), "ClusterID": labels[int(target_id)],
            "GlobalTop10Available": len(group), "PreservedNeighbors": preserved,
            "ExcludedTop10Neighbors": len(group) - preserved,
            "NP@10": preserved / 10.0,
            "GlobalTop10NeighborIDs": ";".join(group.NeighborUserID.astype(int).astype(str)),
            "PreservedNeighborIDs": ";".join(group.loc[group.PreservedWithinCluster, "NeighborUserID"].astype(int).astype(str)),
            "ExcludedNeighborIDs": ";".join(group.loc[~group.PreservedWithinCluster, "NeighborUserID"].astype(int).astype(str)),
        })
    preservation = pd.DataFrame(preservation_rows)
    preservation.to_csv(S3 / "neighbor_preservation_per_user.csv", index=False)

    # NP@10 by K demonstrates how clustering granularity changes global top-10 retention.
    sizes_all = pd.read_csv(S3 / "cluster_sizes_by_k.csv")
    np_by_k = []
    for k_value in sorted(sizes_all.K.unique()):
        labels_k = pd.read_csv(S3 / f"cluster_membership_K{k_value}.csv") if (S3 / f"cluster_membership_K{k_value}.csv").exists() else None
        if labels_k is None:
            # Labels for all K are included in the combined training-user feature export.
            all_labels = pd.read_csv(S3 / "cluster_memberships_all_k.csv")
            labels_map = dict(zip(
                all_labels[all_labels.K == k_value].UserID.astype(int),
                all_labels[all_labels.K == k_value].ClusterID.astype(int)
            ))
        else:
            labels_map = dict(zip(labels_k.UserID.astype(int), labels_k.ClusterID.astype(int)))
        vals = []
        for target_id, group in global_top10.groupby("TargetUserID", sort=False):
            vals.append(sum(labels_map[int(n)] == labels_map[int(target_id)] for n in group.NeighborUserID) / 10.0)
        np_by_k.append({"K": int(k_value), "AverageNP@10": float(np.mean(vals)),
                        "MinimumNP@10": float(np.min(vals)), "MaximumNP@10": float(np.max(vals))})
    np_by_k_df = pd.DataFrame(np_by_k)
    np_by_k_df.to_csv(S3 / "neighbor_preservation_by_k.csv", index=False)
    plt.figure(figsize=(7.5, 4.6))
    plt.plot(np_by_k_df.K, np_by_k_df["AverageNP@10"], marker="o")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Average global top-10 neighbor preservation (NP@10)")
    plt.title("Global Neighbor Preservation by Clustering Granularity")
    plt.tight_layout(); plt.savefig(S3 / "neighbor_preservation_by_k.png", dpi=180); plt.close()

    lowest = preservation.sort_values(["NP@10", "UserID"]).head(5)
    lowest.to_csv(S3 / "five_lowest_neighbor_preservation_users.csv", index=False)

    # Strict-cluster score table computed in Part 1 for the selected K.
    strict_all = pd.read_csv(S3 / "strict_cluster_similarity_scores_selected_k.csv")
    strict_scores = score_map_from_csv(strict_all)
    # The strict model predictions are also retained separately in Part 1.
    strict_predictions = pd.read_csv(S3 / "strict_cluster_test_predictions.csv")

    # Boundary relaxation: append up to five out-of-cluster users from the
    # already calculated global discounted top-10 list. This is a cached shortlist;
    # no held-out ratings are used to choose the external neighbors.
    boundary_scores = {}
    boundary_rows = []
    for target_id in sorted(data["target_ids"]):
        target_cluster = labels[target_id]
        candidates = dict(strict_scores.get(target_id, {}))
        outside = global_top10[
            (global_top10.TargetUserID == target_id) &
            (global_top10.NeighborClusterID != target_cluster)
        ].sort_values(["Similarity", "CommonItems", "NeighborUserID"],
                      ascending=[False, False, True]).head(BOUNDARY_EXTERNAL_LIMIT)
        added = []
        for row in outside.itertuples(index=False):
            neighbor_id = int(row.NeighborUserID)
            candidates[neighbor_id] = (float(row.Similarity), int(row.CommonItems))
            added.append(neighbor_id)
        boundary_scores[target_id] = candidates
        boundary_rows.append({
            "UserID": target_id, "ClusterID": target_cluster,
            "StrictClusterCandidateCount": len(strict_scores.get(target_id, {})),
            "GlobalTop10ExternalAvailable": int((
                (global_top10.TargetUserID == target_id) &
                (global_top10.NeighborClusterID != target_cluster)
            ).sum()),
            "ExternalNeighborsAdded": len(added),
            "ExternalNeighborIDs": ";".join(map(str, added)),
            "BoundaryCandidateCount": len(candidates),
        })
    boundary_details = pd.DataFrame(boundary_rows)
    boundary_details.to_csv(S3 / "boundary_relaxation_external_neighbors.csv", index=False)

    boundary_predictions = predict_test_pairs(
        data["test"], data["target_ids"], boundary_scores, data["item_raters"],
        data["user_means"], data["k"], "Boundary-relaxed cluster CF", labels
    )
    boundary_predictions.to_csv(S3 / "boundary_relaxed_cluster_test_predictions.csv", index=False)

    global_predictions = pd.read_csv(S3 / "global_user_cf_test_predictions.csv")
    global_predictions["Strategy"] = "Global user-based CF"
    strict_predictions["Strategy"] = "Strict cluster user-based CF"
    summary = pd.DataFrame([
        summarize_predictions(global_predictions, "Global user-based CF"),
        summarize_predictions(strict_predictions, f"Strict cluster user-based CF (K={selected_k})"),
        summarize_predictions(boundary_predictions, f"Boundary-relaxed cluster CF (K={selected_k}, up to 5 external)"),
    ])
    summary["KMeansK"] = [np.nan, selected_k, selected_k]
    summary["Similarity"] = data["method"]
    summary["Beta"] = data["beta"]
    summary["NeighborhoodK"] = data["k"]
    summary.to_csv(S3 / "global_strict_boundary_comparison.csv", index=False)

    per_user = per_user_metrics(strict_predictions, "StrictCluster").merge(
        per_user_metrics(boundary_predictions, "BoundaryRelaxed"),
        on="UserID", suffixes=("_Strict", "_Boundary")
    )
    np_join = preservation[["UserID", "NP@10", "PreservedNeighbors", "ExcludedTop10Neighbors"]].merge(
        per_user[["UserID", "MAE_Strict", "MAE_Boundary", "CoveragePercent_Strict", "CoveragePercent_Boundary"]],
        on="UserID", how="left"
    )
    np_join.to_csv(S3 / "neighbor_preservation_vs_prediction_error.csv", index=False)
    valid_corr = np_join.dropna(subset=["NP@10", "MAE_Strict"])
    if len(valid_corr) >= 3:
        rho, p_value = spearmanr(valid_corr["NP@10"], valid_corr["MAE_Strict"])
    else:
        rho, p_value = np.nan, np.nan
    pd.DataFrame([{
        "Correlation": "Spearman NP@10 versus strict-cluster per-user MAE",
        "SpearmanRho": float(rho), "PValue": float(p_value),
        "Users": len(valid_corr),
    }]).to_csv(S3 / "neighbor_preservation_error_association.csv", index=False)
    plt.figure(figsize=(7.5, 4.6))
    plt.scatter(np_join["NP@10"], np_join.MAE_Strict)
    plt.xlabel("Neighbor preservation (NP@10)")
    plt.ylabel("Strict-cluster per-user MAE")
    plt.title("Neighbor Preservation Versus Prediction Error")
    plt.tight_layout(); plt.savefig(S3 / "neighbor_preservation_vs_mae.png", dpi=180); plt.close()

    # Per-test-pair change and identified improvement/worsening cases.
    pair = strict_predictions.merge(
        boundary_predictions, on=["UserID", "MovieID", "ActualRating"],
        suffixes=("_Strict", "_Boundary")
    )
    pair["StrictAbsoluteError"] = abs(pair.ActualRating - pair.PredictedRating_Strict)
    pair["BoundaryAbsoluteError"] = abs(pair.ActualRating - pair.PredictedRating_Boundary)
    pair["BoundaryMinusStrictError"] = pair.BoundaryAbsoluteError - pair.StrictAbsoluteError
    both = pair.dropna(subset=["StrictAbsoluteError", "BoundaryAbsoluteError"])
    strict_only = pair[pair.StrictAbsoluteError.notna() & pair.BoundaryAbsoluteError.isna()]
    boundary_only = pair[pair.StrictAbsoluteError.isna() & pair.BoundaryAbsoluteError.notna()]
    boundary_change_summary = pd.DataFrame([{
        "RequestedTestPairs": len(pair),
        "BothMethodsPredicted": len(both),
        "BoundaryImproved": int((both.BoundaryMinusStrictError < -1e-12).sum()),
        "BoundaryWorsened": int((both.BoundaryMinusStrictError > 1e-12).sum()),
        "UnchangedAbsoluteError": int((both.BoundaryMinusStrictError.abs() <= 1e-12).sum()),
        "StrictOnlyPredictions": len(strict_only),
        "BoundaryOnlyPredictions": len(boundary_only),
    }])
    boundary_change_summary.to_csv(S3 / "boundary_relaxation_change_summary.csv", index=False)
    pair.sort_values("BoundaryMinusStrictError").head(20).to_csv(
        S3 / "boundary_relaxation_improved_cases.csv", index=False
    )
    pair.sort_values("BoundaryMinusStrictError", ascending=False).head(20).to_csv(
        S3 / "boundary_relaxation_worsened_cases.csv", index=False
    )

    common_items = pd.read_csv(S3.parent / "section2_part2" / "selected_20_target_items.csv").MovieID.astype(int)
    common_pairs = set(zip(
        pd.read_csv(S3.parent / "section2_part2" / "user_based_predictions_same_test_pairs.csv").UserID,
        pd.read_csv(S3.parent / "section2_part2" / "user_based_predictions_same_test_pairs.csv").MovieID,
    ))
    selected_predictions = []
    for label_name, frame in [("Global user-based CF", global_predictions),
                              ("Strict cluster user-based CF", strict_predictions),
                              ("Boundary-relaxed cluster CF", boundary_predictions)]:
        subset = frame[[ (int(u), int(m)) in common_pairs for u, m in zip(frame.UserID, frame.MovieID) ]].copy()
        selected_predictions.append(summarize_predictions(subset, label_name))
    pd.DataFrame(selected_predictions).to_csv(S3 / "user_methods_on_section2_common_test_pairs.csv", index=False)

    print("Section 3 Part 2 complete")
    print("Average NP@10:", preservation["NP@10"].mean())
    print("Selected K:", selected_k)
    print("Five lowest-preservation users:\n", lowest[["UserID", "NP@10", "PreservedNeighbors", "ExcludedTop10Neighbors"]].to_string(index=False))
    print("NP@10 vs strict user MAE Spearman rho:", rho, "p:", p_value)
    print("Boundary change summary:\n", boundary_change_summary.to_string(index=False))
    print(summary.to_string(index=False))
    print("External candidate summary:\n", boundary_details[["ExternalNeighborsAdded", "StrictClusterCandidateCount", "BoundaryCandidateCount"]].describe().to_string())
    print("Common-pair cluster comparison:\n", pd.DataFrame(selected_predictions).to_string(index=False))


if __name__ == "__main__":
    main()
