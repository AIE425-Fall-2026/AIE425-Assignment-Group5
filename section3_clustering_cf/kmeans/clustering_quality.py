"""Section 3, Part 1 — Clustering Quality Versus Recommendation Quality.
Owner: Farah Abdelaziz | Student ID: 223102501
"""
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
S3 = ROOT / "results" / "section3"
S3.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "section3_clustering_cf"))
from section3_common import (
    load_inputs, build_similarity_scores, compute_strict_cluster_scores,
    predict_test_pairs, summarize_predictions, per_user_metrics, K_VALUES, SEED
)


def create_training_features(train):
    grouped = train.groupby("UserID")["Rating"]
    features = pd.DataFrame({
        "MeanRating": grouped.mean(),
        "LogOnePlusRatingCount": np.log1p(grouped.count()),
        "RatingStdDev": grouped.std(ddof=0),
    }).reset_index()
    return features


def elbow_choice(k_values, wcss_values):
    x = np.asarray(k_values, dtype=float)
    y = np.asarray(wcss_values, dtype=float)
    x_norm = (x - x.min()) / (x.max() - x.min())
    y_norm = (y - y.min()) / (y.max() - y.min())
    # Maximum perpendicular distance from the line joining the first and last points.
    x1, y1 = x_norm[0], y_norm[0]
    x2, y2 = x_norm[-1], y_norm[-1]
    distances = np.abs((y2-y1)*x_norm - (x2-x1)*y_norm + x2*y1 - y2*x1)
    distances = distances / np.sqrt((y2-y1)**2 + (x2-x1)**2)
    idx = int(np.argmax(distances))
    return int(k_values[idx])


def main():
    data = load_inputs()
    train = data["train"]
    target_ids = data["target_ids"]
    start = time.perf_counter()
    features = create_training_features(train)
    feature_extraction_seconds = time.perf_counter() - start
    feature_cols = ["MeanRating", "LogOnePlusRatingCount", "RatingStdDev"]
    scaler = StandardScaler()
    start = time.perf_counter()
    x_scaled = scaler.fit_transform(features[feature_cols])
    standardization_seconds = time.perf_counter() - start
    scaler_table = pd.DataFrame({
        "Feature": feature_cols,
        "TrainingMean": scaler.mean_,
        "TrainingScaleStdDev": scaler.scale_,
    })
    scaler_table.to_csv(S3 / "feature_standardization_parameters.csv", index=False)
    features.to_csv(S3 / "training_user_features.csv", index=False)

    all_users = features.UserID.astype(int).tolist()
    kmeans_results = []
    cluster_size_rows = []
    labels_by_k = {}
    kmeans_by_k = {}
    with threadpool_limits(limits=1):
        for k_value in K_VALUES:
            start = time.perf_counter()
            model = KMeans(n_clusters=k_value, random_state=SEED, n_init=10, max_iter=300)
            labels = model.fit_predict(x_scaled)
            fit_seconds = time.perf_counter() - start
            # A fixed, reproducible 2,000-user sample bounds silhouette computation cost.
            start = time.perf_counter()
            silhouette = silhouette_score(
                x_scaled, labels, sample_size=min(2000, len(features)),
                random_state=SEED, metric="euclidean"
            )
            silhouette_seconds = time.perf_counter() - start
            counts = pd.Series(labels).value_counts().sort_index()
            kmeans_results.append({
                "K": k_value, "WCSS": float(model.inertia_),
                "SilhouetteScore": float(silhouette),
                "SilhouetteSampleSize": min(2000, len(features)),
                "FeatureExtractionSeconds": feature_extraction_seconds,
                "StandardizationSeconds": standardization_seconds,
                "KMeansFitSeconds": fit_seconds,
                "SilhouetteSeconds": silhouette_seconds,
                "SmallestClusterUsers": int(counts.min()),
                "LargestClusterUsers": int(counts.max()),
            })
            for cluster_id, count in counts.items():
                cluster_size_rows.append({
                    "K": k_value, "ClusterID": int(cluster_id), "Users": int(count)
                })
            labels_by_k[k_value] = dict(zip(all_users, labels.astype(int)))
            kmeans_by_k[k_value] = model

    km_df = pd.DataFrame(kmeans_results)
    cluster_sizes = pd.DataFrame(cluster_size_rows)
    elbow_k = elbow_choice(km_df.K.tolist(), km_df.WCSS.tolist())
    silhouette_k = int(km_df.loc[km_df.SilhouetteScore.idxmax(), "K"])
    # Prefer the elbow configuration when criteria disagree: the smaller search
    # region protects more global neighbors, while silhouette is still reported.
    selected_k = elbow_k
    km_df["ElbowK"] = elbow_k
    km_df["HighestSilhouetteK"] = silhouette_k
    km_df["SelectedK"] = selected_k
    km_df.to_csv(S3 / "kmeans_quality_by_k.csv", index=False)
    cluster_sizes.to_csv(S3 / "cluster_sizes_by_k.csv", index=False)

    plt.figure(figsize=(7.5, 4.6))
    plt.plot(km_df.K, km_df.WCSS, marker="o")
    plt.axvline(elbow_k, linestyle="--", label=f"Elbow K={elbow_k}")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Within-cluster sum of squares (WCSS)")
    plt.title("K-means Elbow Curve (Training User Features)")
    plt.legend(); plt.tight_layout()
    plt.savefig(S3 / "kmeans_elbow_curve.png", dpi=180); plt.close()

    plt.figure(figsize=(7.5, 4.6))
    plt.plot(km_df.K, km_df.SilhouetteScore, marker="o")
    plt.axvline(silhouette_k, linestyle="--", label=f"Highest silhouette K={silhouette_k}")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Silhouette score (sample size 2,000)")
    plt.title("Silhouette Score by K")
    plt.legend(); plt.tight_layout()
    plt.savefig(S3 / "kmeans_silhouette_curve.png", dpi=180); plt.close()

    all_memberships = pd.concat([
        pd.DataFrame({"K": k_value, "UserID": list(label_map), "ClusterID": list(label_map.values())})
        for k_value, label_map in labels_by_k.items()
    ], ignore_index=True)
    all_memberships.to_csv(S3 / "cluster_memberships_all_k.csv", index=False)

    labels = labels_by_k[selected_k]
    membership = pd.DataFrame({"UserID": list(labels), "ClusterID": list(labels.values())})
    membership.to_csv(S3 / "selected_cluster_membership.csv", index=False)

    # Profiles use the original (unstandardized) training-only features.
    prof = features.merge(membership, on="UserID", how="left")
    profiles = prof.groupby("ClusterID").agg(
        Users=("UserID", "count"),
        MeanOfUserMeanRatings=("MeanRating", "mean"),
        MeanTrainingRatingsPerUser=("LogOnePlusRatingCount", lambda s: float(np.expm1(s).mean())),
        MeanUserRatingStdDev=("RatingStdDev", "mean"),
    ).reset_index()
    profiles.to_csv(S3 / "selected_cluster_profiles.csv", index=False)

    global_scores, global_table = build_similarity_scores(
        data["similarities"], data["method"], data["beta"]
    )
    global_predictions = predict_test_pairs(
        data["test"], target_ids, global_scores, data["item_raters"],
        data["user_means"], data["k"], "Global user-based CF"
    )
    global_metric = summarize_predictions(global_predictions, "Global user-based CF")
    per_k_rows = []
    similarity_rows = []
    selected_similarity_seconds = np.nan
    selected_prediction_seconds = np.nan
    selected_predictions = None
    selected_similarity_rows = None

    for k_value in K_VALUES:
        start = time.perf_counter()
        strict_scores, strict_table, comparisons = compute_strict_cluster_scores(
            target_ids, labels_by_k[k_value], data["user_items"],
            data["user_ratings"], data["user_means"], data["beta"]
        )
        sim_seconds = time.perf_counter() - start
        strict_table["K"] = k_value
        similarity_rows.append(strict_table)
        start = time.perf_counter()
        predictions = predict_test_pairs(
            data["test"], target_ids, strict_scores, data["item_raters"],
            data["user_means"], data["k"], f"Strict cluster K={k_value}", labels_by_k[k_value]
        )
        pred_seconds = time.perf_counter() - start
        metrics = summarize_predictions(predictions, f"Strict cluster K={k_value}")
        cluster_member_comparisons = int(sum(
            sum(1 for u in all_users if labels_by_k[k_value][u] == labels_by_k[k_value][target]) - 1
            for target in target_ids
        ))
        per_k_rows.append({
            "K": k_value, **metrics,
            "TargetUserSimilarityComparisons": comparisons,
            "SimilarityStageSeconds": sim_seconds,
            "PredictionStageSeconds": pred_seconds,
            "TheoreticalWithinClusterPairComparisons": int(sum(
                n*(n-1)//2 for n in cluster_sizes.loc[cluster_sizes.K == k_value, "Users"]
            )),
            "SelectedTargetClusterCandidateComparisons": cluster_member_comparisons,
        })
        if k_value == selected_k:
            selected_similarity_seconds = sim_seconds
            selected_prediction_seconds = pred_seconds
            selected_predictions = predictions
            selected_similarity_rows = strict_table

    pd.concat(similarity_rows, ignore_index=True).to_csv(
        S3 / "strict_cluster_similarity_scores_by_k.csv", index=False
    )
    pd.DataFrame(per_k_rows).to_csv(S3 / "strict_cluster_prediction_quality_by_k.csv", index=False)
    global_predictions.to_csv(S3 / "global_user_cf_test_predictions.csv", index=False)
    selected_predictions.to_csv(S3 / "strict_cluster_test_predictions.csv", index=False)
    selected_similarity_rows.to_csv(S3 / "strict_cluster_similarity_scores_selected_k.csv", index=False)

    comparison = pd.DataFrame([
        global_metric,
        summarize_predictions(selected_predictions, f"Strict cluster user-based CF (K={selected_k})")
    ])
    comparison["SelectedSimilarity"] = data["method"]
    comparison["Beta"] = data["beta"]
    comparison["NeighborhoodK"] = data["k"]
    comparison["ClusterCount"] = [np.nan, selected_k]
    comparison.to_csv(S3 / "global_vs_selected_cluster_quality.csv", index=False)

    global_per_user = per_user_metrics(global_predictions, "Global")
    strict_per_user = per_user_metrics(selected_predictions, "StrictCluster")
    global_per_user.merge(strict_per_user, on="UserID", suffixes=("_Global", "_Strict")).to_csv(
        S3 / "global_vs_cluster_per_user_metrics.csv", index=False
    )
    joined = global_predictions.merge(
        selected_predictions, on=["UserID", "MovieID", "ActualRating"],
        suffixes=("_Global", "_Cluster")
    )
    joined["GlobalAbsoluteError"] = abs(joined.ActualRating - joined.PredictedRating_Global)
    joined["ClusterAbsoluteError"] = abs(joined.ActualRating - joined.PredictedRating_Cluster)
    joined["ClusterMinusGlobalAbsoluteError"] = joined.ClusterAbsoluteError - joined.GlobalAbsoluteError
    joined.to_csv(S3 / "global_vs_strict_cluster_prediction_comparison.csv", index=False)

    print("Section 3 Part 1 complete")
    print("Training-only feature rows:", len(features))
    print("Elbow K:", elbow_k, "Highest silhouette K:", silhouette_k, "Selected K:", selected_k)
    print(km_df.to_string(index=False))
    print(comparison.to_string(index=False))
    print(pd.DataFrame(per_k_rows).to_string(index=False))
    print("Selected strict-cluster similarity seconds:", selected_similarity_seconds)
    print("Selected strict-cluster prediction seconds:", selected_prediction_seconds)
    return selected_k


if __name__ == "__main__":
    main()
