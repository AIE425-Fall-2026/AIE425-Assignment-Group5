"""Section 3, Part 3 — Computational Complexity Challenge.
Owner: Ali Osama | Student ID: 223105550
"""
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
S3 = ROOT / "results" / "section3"
S3.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "section3_clustering_cf"))
from section3_common import (
    load_inputs, build_similarity_scores, compute_strict_cluster_scores,
    predict_test_pairs, summarize_predictions, BOUNDARY_EXTERNAL_LIMIT
)


def balanced_pair_count(m, k):
    q, r = divmod(m, k)
    sizes = [q + 1] * r + [q] * (k - r)
    return int(sum(n * (n - 1) // 2 for n in sizes)), sizes


def main():
    data = load_inputs()
    m = int(data["train"].UserID.nunique())
    n_items = int(data["train"].MovieID.nunique())
    target_ids = data["target_ids"]
    method, beta, neighbor_k = data["method"], data["beta"], data["k"]

    membership_all = pd.read_csv(S3 / "cluster_memberships_all_k.csv")
    kmeans = pd.read_csv(S3 / "kmeans_quality_by_k.csv")
    target_quality = pd.read_csv(S3 / "strict_cluster_prediction_quality_by_k.csv")
    global_comparisons = m * (m - 1) // 2
    complexity_rows = []
    imbalance_rows = []
    for k_value in sorted(membership_all.K.unique()):
        counts = membership_all[membership_all.K == k_value].ClusterID.value_counts().sort_index()
        cluster_comparisons = int(sum(int(c) * (int(c) - 1) // 2 for c in counts))
        balanced_comparisons, balanced_sizes = balanced_pair_count(m, int(k_value))
        qrow = target_quality[target_quality.K == k_value].iloc[0]
        krow = kmeans[kmeans.K == k_value].iloc[0]
        dense_cluster_bytes = int(sum(int(c) ** 2 for c in counts) * 8)
        target_candidates = int(qrow.TargetUserSimilarityComparisons)
        complexity_rows.append({
            "K": int(k_value), "Users": m, "ClusterCount": int(k_value),
            "C_global": int(global_comparisons),
            "C_cluster": cluster_comparisons,
            "ComparisonReductionPercent": 100.0 * (1 - cluster_comparisons / global_comparisons),
            "ComparisonReductionFactor_Cglobal_over_Ccluster": global_comparisons / cluster_comparisons,
            "C_cluster_if_perfectly_balanced": balanced_comparisons,
            "ExtraComparisonsDueToObservedImbalance": cluster_comparisons - balanced_comparisons,
            "TargetUserSimilarityComparisons": target_candidates,
            "TargetUserComparisonReductionPercent": 100.0 * (1 - target_candidates / (len(target_ids) * (m - 1))),
            "StrictTargetSimilaritySeconds": float(qrow.SimilarityStageSeconds),
            "StrictTargetPredictionSeconds": float(qrow.PredictionStageSeconds),
            "WCSS": float(krow.WCSS), "SilhouetteScore": float(krow.SilhouetteScore),
            "MAE": float(qrow.MAE), "RMSE": float(qrow.RMSE),
            "CoveragePercent": float(qrow.CoveragePercent),
            "MinClusterUsers": int(counts.min()), "MaxClusterUsers": int(counts.max()),
            "ClusterSizeCV": float(counts.std(ddof=0) / counts.mean()),
            "DenseClusterBlocksBytes": dense_cluster_bytes,
            "DenseClusterBlocksMiB": dense_cluster_bytes / (1024 ** 2),
        })
        imbalance_rows.append({
            "K": int(k_value), "SmallestClusterUsers": int(counts.min()),
            "LargestClusterUsers": int(counts.max()),
            "MeanClusterUsers": float(counts.mean()),
            "ClusterSizeCV": float(counts.std(ddof=0) / counts.mean()),
            "ActualWithinClusterComparisons": cluster_comparisons,
            "BalancedWithinClusterComparisons": balanced_comparisons,
            "ImbalanceExtraComparisons": cluster_comparisons - balanced_comparisons,
            "ImbalanceOverheadPercent": 100.0 * (cluster_comparisons - balanced_comparisons) / balanced_comparisons,
        })
    complexity = pd.DataFrame(complexity_rows)
    complexity.to_csv(S3 / "complexity_comparison_by_k.csv", index=False)
    pd.DataFrame(imbalance_rows).to_csv(S3 / "cluster_imbalance_effect.csv", index=False)

    # Measure the three query strategies on the same 30 target users.
    # Global stage is re-executed here so the reported time is a fresh wall-clock
    # measurement, not a copied estimate. The same mathematical method is used.
    sys.path.insert(0, str(ROOT / "section2_neighborhood_cf" / "user_based"))
    import user_based_cf_analysis as ub
    start = time.perf_counter()
    global_similarities = ub.calculate_similarity_table(
        data["targets"], data["user_items"], data["user_ratings"], data["user_means"]
    )
    global_similarity_seconds = time.perf_counter() - start
    global_scores, global_table = build_similarity_scores(global_similarities, method, beta)
    start = time.perf_counter()
    global_predictions = predict_test_pairs(
        data["test"], target_ids, global_scores, data["item_raters"],
        data["user_means"], neighbor_k, "Global user-based CF"
    )
    global_prediction_seconds = time.perf_counter() - start

    selected_k = int(kmeans.SelectedK.iloc[0])
    labels_df = pd.read_csv(S3 / "selected_cluster_membership.csv")
    labels = dict(zip(labels_df.UserID.astype(int), labels_df.ClusterID.astype(int)))
    start = time.perf_counter()
    strict_scores, strict_table, strict_comparisons = compute_strict_cluster_scores(
        target_ids, labels, data["user_items"], data["user_ratings"],
        data["user_means"], beta
    )
    strict_similarity_seconds = time.perf_counter() - start
    start = time.perf_counter()
    strict_predictions = predict_test_pairs(
        data["test"], target_ids, strict_scores, data["item_raters"],
        data["user_means"], neighbor_k, f"Strict cluster K={selected_k}", labels
    )
    strict_prediction_seconds = time.perf_counter() - start

    # Boundary model reuses the already-computed global top-10 shortlist. This
    # separates its incremental cached retrieval cost from the full global
    # similarity preprocessing cost needed to create that shortlist.
    global_top10 = global_table.groupby("TargetUserID", sort=False).head(10).copy()
    boundary_scores = {}
    start = time.perf_counter()
    shortlist_scans = 0
    external_added = 0
    for target_id in sorted(target_ids):
        target_cluster = labels[target_id]
        candidates = dict(strict_scores.get(target_id, {}))
        shortlist = global_top10[global_top10.TargetUserID == target_id]
        shortlist_scans += len(shortlist)
        outside = shortlist[shortlist.NeighborUserID.map(labels) != target_cluster].head(BOUNDARY_EXTERNAL_LIMIT)
        for row in outside.itertuples(index=False):
            candidates[int(row.NeighborUserID)] = (float(row.Similarity), int(row.CommonItems))
            external_added += 1
        boundary_scores[target_id] = candidates
    boundary_retrieval_seconds = time.perf_counter() - start
    start = time.perf_counter()
    boundary_predictions = predict_test_pairs(
        data["test"], target_ids, boundary_scores, data["item_raters"],
        data["user_means"], neighbor_k, f"Boundary-relaxed K={selected_k}", labels
    )
    boundary_prediction_seconds = time.perf_counter() - start

    selected_members = membership_all[membership_all.K == selected_k]
    sizes = selected_members.ClusterID.value_counts()
    cluster_comparisons = int(sum(int(c) * (int(c) - 1) // 2 for c in sizes))
    dense_global_bytes = int(m * m * 8)
    dense_cluster_bytes = int(sum(int(c) ** 2 for c in sizes) * 8)
    dense_item_bytes = int(n_items * n_items * 8)
    strict_target_comparisons = int(strict_comparisons)
    global_target_comparisons = int(len(target_ids) * (m - 1))

    runtime_rows = [
        {
            "Strategy": "Global user-based CF",
            "SimilarityStageSeconds": global_similarity_seconds,
            "NeighborRetrievalSeconds": 0.0,
            "PredictionStageSeconds": global_prediction_seconds,
            "EndToEndSeconds": global_similarity_seconds + global_prediction_seconds,
            "SimilarityComparisonsFor30Targets": global_target_comparisons,
            "CrossClusterSearchComparisons": 0,
            "Notes": "All 6,039 eligible users compared with each of the 30 target users.",
        },
        {
            "Strategy": f"Strict cluster user-based CF (K={selected_k})",
            "SimilarityStageSeconds": strict_similarity_seconds,
            "NeighborRetrievalSeconds": 0.0,
            "PredictionStageSeconds": strict_prediction_seconds,
            "EndToEndSeconds": strict_similarity_seconds + strict_prediction_seconds,
            "SimilarityComparisonsFor30Targets": strict_target_comparisons,
            "CrossClusterSearchComparisons": 0,
            "Notes": "Similarities are computed only against users in the target user's cluster.",
        },
        {
            "Strategy": f"Boundary-relaxed CF (K={selected_k}, cached top-10)",
            "SimilarityStageSeconds": 0.0,
            "NeighborRetrievalSeconds": boundary_retrieval_seconds,
            "PredictionStageSeconds": boundary_prediction_seconds,
            "EndToEndSeconds": boundary_retrieval_seconds + boundary_prediction_seconds,
            "SimilarityComparisonsFor30Targets": strict_target_comparisons,
            # The online boundary lookup scans the cached top-10 entries only;
            # it does not recompute all cross-cluster similarities. The full
            # global target-neighbor stage is reported separately as offline cost.
            "CrossClusterSearchComparisons": shortlist_scans,
            "GlobalSimilarityPreprocessingComparisons": global_target_comparisons,
            "Notes": f"Incremental online stage scans {shortlist_scans} cached global top-10 entries and adds {external_added} external neighbors. The global similarity preprocessing ({global_similarity_seconds:.4f}s; {global_target_comparisons} target-neighbor comparisons) is required offline to create the cache.",
        },
    ]
    runtime = pd.DataFrame(runtime_rows)
    runtime.to_csv(S3 / "measured_runtime_by_strategy.csv", index=False)

    memory_rows = [
        {"Matrix": "Dense global user-user similarity matrix", "Dimensions": f"{m} x {m}",
         "EstimatedBytes": dense_global_bytes, "EstimatedMiB": dense_global_bytes / (1024 ** 2),
         "Calculation": "m * m * 8 bytes (64-bit float)"},
        {"Matrix": f"Dense within-cluster blocks (K={selected_k})", "Dimensions": f"sum of {len(sizes)} blocks",
         "EstimatedBytes": dense_cluster_bytes, "EstimatedMiB": dense_cluster_bytes / (1024 ** 2),
         "Calculation": "sum(m_c * m_c) * 8 bytes (64-bit float)"},
        {"Matrix": "Dense item-item similarity matrix", "Dimensions": f"{n_items} x {n_items}",
         "EstimatedBytes": dense_item_bytes, "EstimatedMiB": dense_item_bytes / (1024 ** 2),
         "Calculation": "n_items * n_items * 8 bytes (64-bit float)"},
        {"Matrix": "Stored global top-10 shortlist for selected target users", "Dimensions": f"{len(target_ids)} x 10",
         "EstimatedBytes": int(global_top10.memory_usage(index=True, deep=True).sum()),
         "EstimatedMiB": int(global_top10.memory_usage(index=True, deep=True).sum()) / (1024 ** 2),
         "Calculation": "Actual pandas table memory, not a dense matrix estimate"},
    ]
    pd.DataFrame(memory_rows).to_csv(S3 / "estimated_memory_by_strategy.csv", index=False)

    # Explicitly separate one-time/offline preparation from online query stages.
    # Item-based matrix and similarity construction are precomputed before item scoring.
    s2_runtime = pd.read_csv(ROOT / "results" / "section2_cost" / "measured_runtime_comparison.csv")
    stage_time = dict(zip(s2_runtime.Stage, s2_runtime.WallClockSeconds))
    selected_kmeans_row = kmeans[kmeans.K == selected_k].iloc[0]
    feature_preparation = float(selected_kmeans_row.FeatureExtractionSeconds + selected_kmeans_row.StandardizationSeconds)
    kmeans_fit = float(selected_kmeans_row.KMeansFitSeconds)
    global_top10_precompute = global_similarity_seconds
    offline_online_rows = [
        {
            "Strategy": "Global user-based CF",
            "OfflineFeatureOrModelPreparationSeconds": float(stage_time.get("User-based: build user histories", np.nan)),
            "OfflineSimilarityOrIndexPreparationSeconds": 0.0,
            "OnlineTargetSimilarityOrRetrievalSeconds": global_similarity_seconds,
            "OnlinePredictionSeconds": global_prediction_seconds,
            "OnlineTotalSeconds": global_similarity_seconds + global_prediction_seconds,
            "AdditionalNotes": "User histories are prepared once; per-target similarities are computed during the measured query stage.",
        },
        {
            "Strategy": f"Strict clustering-based user CF (K={selected_k})",
            "OfflineFeatureOrModelPreparationSeconds": feature_preparation + kmeans_fit,
            "OfflineSimilarityOrIndexPreparationSeconds": 0.0,
            "OnlineTargetSimilarityOrRetrievalSeconds": strict_similarity_seconds,
            "OnlinePredictionSeconds": strict_prediction_seconds,
            "OnlineTotalSeconds": strict_similarity_seconds + strict_prediction_seconds,
            "AdditionalNotes": f"Offline feature extraction/standardization={feature_preparation:.4f}s; K-means fit={kmeans_fit:.4f}s. No cross-cluster search is performed online.",
        },
        {
            "Strategy": f"Boundary-relaxed clustering-based user CF (K={selected_k})",
            "OfflineFeatureOrModelPreparationSeconds": feature_preparation + kmeans_fit,
            "OfflineSimilarityOrIndexPreparationSeconds": global_top10_precompute,
            "OnlineTargetSimilarityOrRetrievalSeconds": boundary_retrieval_seconds,
            "OnlinePredictionSeconds": boundary_prediction_seconds,
            "OnlineTotalSeconds": boundary_retrieval_seconds + boundary_prediction_seconds,
            "AdditionalNotes": f"Requires global top-10 similarity precomputation={global_top10_precompute:.4f}s offline; online stage reuses this cached list and adds up to five external neighbors.",
        },
        {
            "Strategy": "Global item-based CF",
            "OfflineFeatureOrModelPreparationSeconds": float(stage_time.get("Item-based: build sparse matrices", np.nan)),
            "OfflineSimilarityOrIndexPreparationSeconds": float(stage_time.get("Item-based: adjusted-cosine similarities", np.nan)),
            "OnlineTargetSimilarityOrRetrievalSeconds": 0.0,
            "OnlinePredictionSeconds": float(stage_time.get("Item-based: test prediction/evaluation", np.nan)),
            "OnlineTotalSeconds": float(stage_time.get("Item-based: test prediction/evaluation", np.nan)),
            "AdditionalNotes": "Sparse matrices and adjusted-cosine item similarities are constructed offline; the recorded online stage is target test-pair prediction/evaluation.",
        },
    ]
    pd.DataFrame(offline_online_rows).to_csv(S3 / "offline_online_costs.csv", index=False)

    best_user_item = pd.read_csv(ROOT / "results" / "section2_part2" / "user_based_predictions_same_test_pairs.csv")
    best_item_item = pd.read_csv(ROOT / "results" / "section2_part2" / "item_based_predictions_same_test_pairs.csv")
    common_pairs = set(zip(best_user_item.UserID.astype(int), best_user_item.MovieID.astype(int)))
    strict_common = strict_predictions[[
        (int(u), int(movie)) in common_pairs
        for u, movie in zip(strict_predictions.UserID, strict_predictions.MovieID)
    ]].copy()
    boundary_common = boundary_predictions[[
        (int(u), int(movie)) in common_pairs
        for u, movie in zip(boundary_predictions.UserID, boundary_predictions.MovieID)
    ]].copy()

    common_rows = [
        summarize_predictions(best_user_item, "Global user-based CF"),
        summarize_predictions(best_item_item, "Global item-based CF"),
        summarize_predictions(strict_common, f"Strict clustering-based user CF (K={selected_k})"),
        summarize_predictions(boundary_common, f"Boundary-relaxed clustering-based user CF (K={selected_k})"),
    ]
    final = pd.DataFrame(common_rows)
    final["CommonEvaluationScope"] = "The same matched test user-item pairs: 30 target users and the selected Section 2 target items"
    final.to_csv(S3 / "final_engineering_comparison_common_test_pairs.csv", index=False)

    # Dataset-specific cluster imbalance calculations for the selected K.
    balanced_c, balanced_sizes = balanced_pair_count(m, selected_k)
    selected_imbalance = pd.DataFrame([{
        "K": selected_k, "Users": m,
        "SmallestCluster": int(sizes.min()), "LargestCluster": int(sizes.max()),
        "MeanClusterSize": float(sizes.mean()),
        "ClusterSizeCV": float(sizes.std(ddof=0) / sizes.mean()),
        "ActualCcluster": cluster_comparisons,
        "BalancedCcluster": balanced_c,
        "ExtraComparisonsFromImbalance": cluster_comparisons - balanced_c,
    }])
    selected_imbalance.to_csv(S3 / "selected_k_imbalance_detail.csv", index=False)

    # Direct outputs for questions Q3.1-Q3.12, populated only from measured data.
    q = pd.read_csv(S3 / "global_strict_boundary_comparison.csv")
    g = q[q.Method == "Global user-based CF"].iloc[0]
    st = q[q.Method.str.startswith("Strict cluster")].iloc[0]
    br = q[q.Method.str.startswith("Boundary-relaxed")].iloc[0]
    np_summary = pd.read_csv(S3 / "neighbor_preservation_per_user.csv")
    mean_np = float(np_summary["NP@10"].mean())
    negative_pearson_summary = pd.read_csv(S3 / "same_cluster_negative_pearson_summary.csv").iloc[0]
    boundary_changes = pd.read_csv(S3 / "boundary_relaxation_change_summary.csv").iloc[0]
    np_corr = pd.read_csv(S3 / "neighbor_preservation_error_association.csv").iloc[0]
    selected_krow = kmeans[kmeans.K == selected_k].iloc[0]
    best_sil_row = kmeans.loc[kmeans.SilhouetteScore.idxmax()]
    selected_q = target_quality[target_quality.K == selected_k].iloc[0]
    k5 = target_quality[target_quality.K == 5].iloc[0]
    k50 = target_quality[target_quality.K == 50].iloc[0]
    target_red = float(selected_q.TargetUserSimilarityComparisons) / global_target_comparisons
    overall_red = float(selected_imbalance.ActualCcluster.iloc[0]) / global_comparisons
    runtime_g = global_similarity_seconds + global_prediction_seconds
    runtime_s = strict_similarity_seconds + strict_prediction_seconds
    qtext = f"""AIE425 Section 3 — Analytical Questions (Q3.1–Q3.12)

Q3.1 Does the clustering configuration with the highest silhouette score necessarily produce the most accurate recommendations?
No. The highest sampled silhouette score occurs at K={int(best_sil_row.K)} ({float(best_sil_row.SilhouetteScore):.4f}), while the elbow method selects K={selected_k}. The strict-cluster recommender at selected K has MAE={float(st.MAE):.4f} and RMSE={float(st.RMSE):.4f}, compared with global CF MAE={float(g.MAE):.4f} and RMSE={float(g.RMSE):.4f}. Silhouette measures geometric separation of the three engineered user features, not rating-prediction error.

Q3.2 Can users belonging to the same cluster have negative Pearson correlation?
Yes. The clusters are formed from mean rating, log(1 + rating count), and rating standard deviation; Pearson correlation measures agreement on co-rated item deviations. Similar feature summaries therefore do not prevent different item-level preferences. Among {int(negative_pearson_summary.SameClusterPairsWithDefinedPearson):,} within-cluster pairs with defined Pearson values, {int(negative_pearson_summary.SameClusterPairsWithNegativePearson):,} ({100*float(negative_pearson_summary.NegativePearsonShareAmongDefined):.2f}%) are negative. The examples are listed in same_cluster_negative_pearson_examples.csv.

Q3.3 Why might clustering users according to their average ratings fail to group users with genuinely similar preferences?
Average rating, activity, and rating spread summarize rating behavior but do not encode which movies a user likes or dislikes. Two users can have similar means and activity levels while rating different items in opposite ways. The low global top-10 preservation measured below illustrates that these features are not a direct substitute for preference similarity.

Q3.4 Is a compact, well-separated cluster necessarily a suitable neighborhood for collaborative filtering?
No. Suitability depends on preserving users who provide useful co-rating evidence for predictions. At K={selected_k}, mean NP@10 is {mean_np:.4f}; strict-cluster coverage is {float(st.CoveragePercent):.2f}% and MAE is {float(st.MAE):.4f}. Geometric compactness alone does not guarantee neighbor preservation or recommendation quality.

Q3.5 Can two users assigned to different clusters be more similar than two users assigned to the same cluster?
Yes. The global top-10 lists include highly ranked neighbors outside the target user's cluster. Each target's global top-10 membership and cluster assignments are documented in global_top10_neighbors_with_cluster_membership.csv; the five lowest-preservation users have zero of their global top-10 neighbors inside their assigned cluster.

Q3.6 If clustering removes 80% of candidate neighbors but preserves only 40% of the original top-10 neighbors, is this necessarily a good trade-off?
No. Candidate reduction is useful only when the remaining users retain enough predictive evidence. The selected-K target search reduces the number of target-neighbor similarity comparisons by {100*(1-target_red):.2f}%, while mean NP@10 is only {mean_np:.4f}. In the measured full target-user test set, strict clustering changes MAE from {float(g.MAE):.4f} to {float(st.MAE):.4f} and coverage from {float(g.CoveragePercent):.2f}% to {float(st.CoveragePercent):.2f}%. These results show why the accuracy and coverage effect must be checked, not inferred from comparison reduction alone.

Q3.7 Does restoring the excluded neighbors always improve prediction accuracy?
No. Among the {int(boundary_changes.BothMethodsPredicted)} test pairs predicted by both strategies, boundary relaxation improves {int(boundary_changes.BoundaryImproved)}, worsens {int(boundary_changes.BoundaryWorsened)}, and leaves {int(boundary_changes.UnchangedAbsoluteError)} absolute errors unchanged; it also yields {int(boundary_changes.BoundaryOnlyPredictions)} boundary-only and {int(boundary_changes.StrictOnlyPredictions)} strict-only predictions. Across all {int(br.Requested)} target-user test requests, it changes MAE from {float(st.MAE):.4f} to {float(br.MAE):.4f}, RMSE from {float(st.RMSE):.4f} to {float(br.RMSE):.4f}, and coverage from {float(st.CoveragePercent):.2f}% to {float(br.CoveragePercent):.2f}%. Example improved and worsened pairs are saved in boundary_relaxation_improved_cases.csv and boundary_relaxation_worsened_cases.csv.

Q3.8 How does the number of clusters affect the probability of excluding useful neighbors?
As K increases, clusters generally become smaller, so fewer candidate users remain in the target's cluster and fewer global neighbors can be retained. In this experiment, target-neighbor comparisons decrease from {int(k5.TargetUserSimilarityComparisons):,} at K=5 to {int(k50.TargetUserSimilarityComparisons):,} at K=50; the average NP@10 by K is listed in neighbor_preservation_by_k.csv. Cluster imbalance means the decline is not perfectly uniform across users.

Q3.9 Why might a 90% reduction in similarity comparisons produce a much smaller reduction in total execution time?
Similarity comparisons are only one part of the pipeline. Feature extraction, standardization, K-means fitting, candidate indexing, memory access, and prediction still consume time. Here, selected-K target similarity comparisons fall by {100*(1-target_red):.2f}%, while measured global and strict query-stage totals are {runtime_g:.4f}s and {runtime_s:.4f}s respectively; the runtime reduction is {100*(1-runtime_s/runtime_g):.2f}%, not identical to the comparison-count reduction.

Q3.10 Can increasing the number of clusters reduce computational cost while increasing prediction error?
Yes. From K=5 to K=50, measured target similarity comparisons fall from {int(k5.TargetUserSimilarityComparisons):,} to {int(k50.TargetUserSimilarityComparisons):,}, while strict-cluster MAE changes from {float(k5.MAE):.4f} to {float(k50.MAE):.4f}, RMSE from {float(k5.RMSE):.4f} to {float(k50.RMSE):.4f}, and coverage from {float(k5.CoveragePercent):.2f}% to {float(k50.CoveragePercent):.2f}%. This is the granularity trade-off observed in the experiment.

Q3.11 Why can two clustering configurations with the same number of clusters require substantially different numbers of similarity comparisons?
The comparison count is sum(m_c(m_c-1)/2), so it depends on the full cluster-size distribution, not only K. For selected K={selected_k}, the smallest cluster has {int(selected_imbalance.SmallestCluster.iloc[0])} users and the largest has {int(selected_imbalance.LargestCluster.iloc[0])}; the observed cluster distribution requires {cluster_comparisons:,} within-cluster pair comparisons versus {balanced_c:,} for perfectly balanced clusters of the same K.

Q3.12 Under what conditions might clustering introduce more overhead than the computational savings it provides?
Clustering may not pay off when the user population is small, clusters are highly imbalanced, the model is frequently retrained, K-means preprocessing is repeated often, or boundary relaxation requires global neighbor computation. The boundary strategy in this implementation reuses the Section 2 global top-10 cache; creating that cache still requires {global_target_comparisons:,} comparisons across the 30 target users. Its incremental cached lookup is small, but its end-to-end cost includes the global similarity preprocessing.
"""
    (S3 / "section3_discussion_questions.txt").write_text(qtext, encoding="utf-8")

    print("Section 3 Part 3 complete")
    print("Global comparisons:", f"{global_comparisons:,}")
    print("Selected K:", selected_k, "C_cluster:", f"{cluster_comparisons:,}",
          "Reduction:", f"{100*(1-cluster_comparisons/global_comparisons):.2f}%")
    print("Global vs strict measured time:", runtime_g, runtime_s)
    print(runtime.to_string(index=False))
    print(final.to_string(index=False))
    print("Memory estimates:\n", pd.DataFrame(memory_rows).to_string(index=False))


if __name__ == "__main__":
    main()
