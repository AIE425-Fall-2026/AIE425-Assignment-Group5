# AIE425 Assignment Group 5 | Ali Osama (223105550), Jana Mohamed (223103134), Farah Abdelaziz (223102501)
"""Section 3, Part 4 — Final Engineering Decision.
Group integration; Section 3 authors are listed in TEAM_INFO.md.
"""
from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
S3 = ROOT / "results" / "section3"
S3.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "section3_clustering_cf"))
from section3_common import load_inputs


def main():
    data = load_inputs()
    m = int(data["train"].UserID.nunique())
    n_items = int(data["train"].MovieID.nunique())
    cglobal = m * (m - 1) // 2
    selected_k = int(pd.read_csv(S3 / "kmeans_quality_by_k.csv").SelectedK.iloc[0])
    cx = pd.read_csv(S3 / "complexity_comparison_by_k.csv")
    selected_complexity = cx[cx.K == selected_k].iloc[0]
    ccluster = int(selected_complexity.C_cluster)
    dense_global = (m * m * 8) / (1024 ** 2)
    dense_cluster = float(selected_complexity.DenseClusterBlocksMiB)
    dense_item = (n_items * n_items * 8) / (1024 ** 2)

    accuracy = pd.read_csv(S3 / "final_engineering_comparison_common_test_pairs.csv")
    runtime = pd.read_csv(S3 / "measured_runtime_by_strategy.csv")
    s2_runtime = pd.read_csv(ROOT / "results" / "section2_cost" / "measured_runtime_comparison.csv")
    s2_problem = pd.read_csv(ROOT / "results" / "section2_cost" / "benchmark_problem_size.csv")
    user_runtime = runtime[runtime.Strategy == "Global user-based CF"].iloc[0]
    strict_runtime = runtime[runtime.Strategy.str.startswith("Strict cluster")].iloc[0]
    boundary_runtime = runtime[runtime.Strategy.str.startswith("Boundary-relaxed")].iloc[0]
    item_similarity = s2_runtime[s2_runtime.Stage == "Item-based: adjusted-cosine similarities"].iloc[0]
    item_preparation = s2_runtime[s2_runtime.Stage == "Item-based: build sparse matrices"].iloc[0]
    item_prediction = s2_runtime[s2_runtime.Stage == "Item-based: test prediction/evaluation"].iloc[0]
    target_comparisons = int(s2_problem.loc[
        s2_problem.Quantity == "User-based target-neighbor comparisons", "Value"
    ].iloc[0])
    item_comparisons = int(s2_problem.loc[
        s2_problem.Quantity == "Item-based target-item candidate comparisons", "Value"
    ].iloc[0])
    cross_cluster = int(boundary_runtime.CrossClusterSearchComparisons)
    boundary_end_to_end = (
        float(user_runtime.SimilarityStageSeconds) +
        float(boundary_runtime.NeighborRetrievalSeconds) +
        float(boundary_runtime.PredictionStageSeconds)
    )
    boundary_shortlist_mem = float(pd.read_csv(S3 / "estimated_memory_by_strategy.csv").loc[
        lambda x: x.Matrix == "Stored global top-10 shortlist for selected target users", "EstimatedMiB"
    ].iloc[0])

    resource = {
        "Global user-based CF": {
            "ComparisonType": "User-user; full theoretical all-pairs",
            "SimilarityComparisons": cglobal,
            "TargetUserComparisons": target_comparisons,
            "SimilaritySeconds": float(user_runtime.SimilarityStageSeconds),
            "RetrievalSeconds": 0.0,
            "PredictionSeconds": float(user_runtime.PredictionStageSeconds),
            "EndToEndSeconds": float(user_runtime.EndToEndSeconds),
            "EstimatedDenseMemoryMiB": dense_global,
            "Limitations": "Highest full-target accuracy and coverage; requires global similarity search.",
        },
        "Global item-based CF": {
            "ComparisonType": "20 target items × 3,705 candidate items",
            "SimilarityComparisons": item_comparisons,
            "TargetUserComparisons": item_comparisons,
            "SimilaritySeconds": float(item_similarity.WallClockSeconds),
            "RetrievalSeconds": float(item_preparation.WallClockSeconds),
            "PredictionSeconds": float(item_prediction.WallClockSeconds),
            "EndToEndSeconds": float(item_similarity.WallClockSeconds + item_preparation.WallClockSeconds + item_prediction.WallClockSeconds),
            "EstimatedDenseMemoryMiB": dense_item,
            "Limitations": "Adjusted cosine; common scope has lower coverage. Infrequent-item test evidence is sparse.",
        },
        f"Strict clustering-based user CF (K={selected_k})": {
            "ComparisonType": "Within-cluster user-user pairs; full theoretical sum",
            "SimilarityComparisons": ccluster,
            "TargetUserComparisons": int(strict_runtime.SimilarityComparisonsFor30Targets),
            "SimilaritySeconds": float(strict_runtime.SimilarityStageSeconds),
            "RetrievalSeconds": 0.0,
            "PredictionSeconds": float(strict_runtime.PredictionStageSeconds),
            "EndToEndSeconds": float(strict_runtime.EndToEndSeconds),
            "EstimatedDenseMemoryMiB": dense_cluster,
            "Limitations": "Excludes many global top-10 users; some target predictions lose coverage/accuracy.",
        },
        f"Boundary-relaxed clustering-based user CF (K={selected_k})": {
            "ComparisonType": "Global top-10 preprocessing plus cached cluster-boundary shortlist",
            "SimilarityComparisons": cglobal,
            "TargetUserComparisons": target_comparisons,
            "SimilaritySeconds": float(user_runtime.SimilarityStageSeconds),
            "RetrievalSeconds": float(boundary_runtime.NeighborRetrievalSeconds),
            "PredictionSeconds": float(boundary_runtime.PredictionStageSeconds),
            "EndToEndSeconds": boundary_end_to_end,
            "EstimatedDenseMemoryMiB": dense_global + boundary_shortlist_mem,
            "Limitations": "Adds up to five external neighbors but depends on the global top-10 cache and its offline cost.",
        },
    }

    rows = []
    for rec in accuracy.to_dict("records"):
        r = resource[rec["Method"]]
        rows.append({**rec, **r})
    decision = pd.DataFrame(rows)
    decision.to_csv(S3 / "final_engineering_decision.csv", index=False)

    full = pd.read_csv(S3 / "global_strict_boundary_comparison.csv")
    global_full = full[full.Method == "Global user-based CF"].iloc[0]
    strict_full = full[full.Method.str.startswith("Strict cluster")].iloc[0]
    boundary_full = full[full.Method.str.startswith("Boundary-relaxed")].iloc[0]
    reduction = 100.0 * (1 - ccluster / cglobal)
    runtime_reduction = 100.0 * (1 - float(strict_runtime.EndToEndSeconds) / float(user_runtime.EndToEndSeconds))
    memory_reduction = 100.0 * (1 - dense_cluster / dense_global)
    mae_increase = 100.0 * (float(strict_full.MAE) / float(global_full.MAE) - 1)
    coverage_drop = float(global_full.CoveragePercent - strict_full.CoveragePercent)
    item_common = decision[decision.Method == "Global item-based CF"].iloc[0]
    strict_common = decision[decision.Method.str.startswith("Strict clustering-based")].iloc[0]
    boundary_common = decision[decision.Method.str.startswith("Boundary-relaxed")].iloc[0]

    text = f"""AIE425 Section 3, Part 4 — Final Engineering Decision

Recommended configuration: strict clustering-based user CF with K={selected_k}, mean-centered cosine similarity, significance threshold β={data['beta']}, and neighborhood size k={data['k']}.

The selection is based on the observed balance between recommendation quality and computational cost, not on the lowest isolated error or lowest isolated cost. On the complete 30-target-user test scope (1,216 requests), global user-based CF achieved MAE {float(global_full.MAE):.4f}, RMSE {float(global_full.RMSE):.4f}, and {float(global_full.CoveragePercent):.2f}% coverage. Strict clustering at K={selected_k} achieved MAE {float(strict_full.MAE):.4f}, RMSE {float(strict_full.RMSE):.4f}, and {float(strict_full.CoveragePercent):.2f}% coverage. The MAE increase relative to global CF is {mae_increase:.2f}% and coverage decreases by {coverage_drop:.2f} percentage points.

In exchange, the all-user theoretical similarity comparison count falls from {cglobal:,} to {ccluster:,}, a {reduction:.2f}% reduction. For the 30 evaluated target users, actual target-neighbor comparisons fall from {target_comparisons:,} to {int(strict_runtime.SimilarityComparisonsFor30Targets):,}. The measured similarity-plus-prediction stage falls from {float(user_runtime.EndToEndSeconds):.4f}s to {float(strict_runtime.EndToEndSeconds):.4f}s ({runtime_reduction:.2f}% lower), and estimated dense similarity storage falls from {dense_global:.2f} MiB to {dense_cluster:.2f} MiB ({memory_reduction:.2f}% lower).

The matched 39-pair comparison provides an additional check on the same user-item requests. Strict clustering produces MAE {float(strict_common.MAE):.4f}, RMSE {float(strict_common.RMSE):.4f}, and {float(strict_common.CoveragePercent):.2f}% coverage, compared with global user-based CF MAE {float(decision[decision.Method == 'Global user-based CF'].MAE.iloc[0]):.4f} and RMSE {float(decision[decision.Method == 'Global user-based CF'].RMSE.iloc[0]):.4f}. Item-based CF has the lowest MAE on this matched subset ({float(item_common.MAE):.4f}), but predicts only {int(item_common.Predicted)} of {int(item_common.Requested)} requests ({float(item_common.CoveragePercent):.2f}% coverage); therefore, its lower MAE alone is not sufficient to make it the preferred configuration. Its infrequent-item test subset contains only two target-user observations, so that subgroup result is descriptive rather than a strong general conclusion.

Boundary relaxation raises full-scope coverage from {float(strict_full.CoveragePercent):.2f}% to {float(boundary_full.CoveragePercent):.2f}% and changes MAE from {float(strict_full.MAE):.4f} to {float(boundary_full.MAE):.4f}. However, finding external candidates relies on the global top-10 shortlist, which itself requires the global similarity stage. Its online cached retrieval is fast, but its end-to-end preprocessing requirement removes most of the computational advantage over global CF. It is therefore not selected as the primary configuration.

Why the cheapest option is not automatically the most appropriate:
1. Coverage matters: a method with lower MAE on its predicted subset can still fail to return predictions for many requested ratings. Item-based CF misses 6 of the 39 matched requests.
2. Prediction quality matters beyond MAE: item-based CF has lower MAE but higher RMSE than strict clustering on the matched scope, indicating larger errors remain.
3. End-to-end cost matters: boundary relaxation has a small online cost only because the global top-10 neighbor cache has already been computed. The offline global similarity cost must not be ignored.

Dataset-specific conclusion: for this MovieLens 1M split, this particular 30-user low/medium/high activity target sample, the three training-derived clustering features, and β={data['beta']}/k={data['k']}, strict K={selected_k} gives the best measured efficiency-quality trade-off. The conclusion should not be generalized automatically to other datasets, user cohorts, feature sets, or split seeds. A larger target sample and additional preference-oriented features may change neighbor preservation and the selected K.

Engineering caveat: global CF remains preferable when maximum coverage and the lowest full-target error are mandatory. Strict cluster CF is recommended when the measured computational savings justify the modest loss in full-scope prediction performance.
"""
    (S3 / "final_engineering_decision.txt").write_text(text, encoding="utf-8")

    # Accuracy trade-off visualization on the 39 common observations.
    plt.figure(figsize=(8.5, 5.0))
    plt.scatter(decision.CoveragePercent, decision.MAE)
    label_offsets = {
        "Global user-based CF": (8, 13),
        "Global item-based CF": (8, 7),
        f"Strict clustering-based user CF (K={selected_k})": (8, -13),
        f"Boundary-relaxed clustering-based user CF (K={selected_k})": (8, -1),
    }
    for row in decision.itertuples(index=False):
        short_label = row.Method.replace(" clustering-based", "\ncluster")
        plt.annotate(short_label,
                     (row.CoveragePercent, row.MAE), fontsize=7.5,
                     xytext=label_offsets.get(row.Method, (8, 5)),
                     textcoords="offset points")
    plt.xlim(82, 104)
    plt.ylim(float(decision.MAE.min()) - 0.01, float(decision.MAE.max()) + 0.025)
    plt.xlabel("Prediction coverage (%)")
    plt.ylabel("MAE on the common test-pair scope")
    plt.title("Accuracy–Coverage Trade-off Across Recommender Configurations")
    plt.tight_layout(); plt.savefig(S3 / "final_accuracy_coverage_tradeoff.png", dpi=180); plt.close()

    print("Section 3 Part 4 complete")
    print(decision.to_string(index=False))
    print("Recommendation: strict clustering-based user CF at K=", selected_k)
    print("Theoretical comparison reduction:", f"{reduction:.2f}%")
    print("Measured target-stage time reduction:", f"{runtime_reduction:.2f}%")
    print("Memory reduction:", f"{memory_reduction:.2f}%")


if __name__ == "__main__":
    main()
