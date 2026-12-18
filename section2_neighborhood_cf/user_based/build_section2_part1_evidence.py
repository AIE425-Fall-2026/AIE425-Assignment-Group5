# AIE425 Section 2 Part 1 | Farah Abdelaziz (223102501)
"""
AIE425 Intelligent Recommender Systems - Assignment 1
Section 2, Part 1: Numeric evidence builder
Student: Farah Abdelaziz | Student ID: 223102501

Regenerates examples from the current shared split. No target-user IDs or
similarity values are hardcoded.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "section2_part1"
SHARED = ROOT / "results" / "shared"
METHODS = ["Raw Cosine", "Mean-Centered Cosine", "Pearson"]


def choose_q21_pair(similarities):
    candidates = similarities[
        (similarities["CommonItems"] >= 10)
        & (similarities["Raw Cosine"] >= 0.90)
        & similarities["Pearson"].notna()
        & (similarities["Pearson"] <= -0.50)
    ].copy()
    if candidates.empty:
        candidates = similarities[
            (similarities["CommonItems"] >= 5)
            & similarities["Raw Cosine"].notna()
            & similarities["Pearson"].notna()
            & (similarities["Pearson"] < 0)
        ].copy()
    if candidates.empty:
        raise ValueError("No actual user pair supports the Q2.1 numerical example.")
    return candidates.sort_values(
        ["Pearson", "Raw Cosine", "CommonItems"],
        ascending=[True, False, False]
    ).iloc[0]


def main():
    train = pd.read_csv(SHARED / "train_ratings.csv")
    similarities = pd.read_csv(OUT / "all_user_similarities.csv")
    top10 = pd.read_csv(OUT / "top10_neighbors_by_similarity.csv")
    changes = pd.read_csv(OUT / "neighbor_ranking_changes.csv")
    baseline = pd.read_csv(OUT / "case1_test_predictions.csv")
    discounted = pd.read_csv(OUT / "case2_discount_test_predictions.csv")
    best_beta = pd.read_csv(OUT / "best_beta_by_validation.csv")

    means = train.groupby("UserID").Rating.mean().to_dict()
    histories = {
        int(user_id): dict(zip(group.MovieID.astype(int), group.Rating.astype(float)))
        for user_id, group in train.groupby("UserID")
    }

    # Q2.1: raw cosine can be positive while Pearson is strongly negative.
    pair = choose_q21_pair(similarities)
    target_id, neighbor_id = int(pair.TargetUserID), int(pair.NeighborUserID)
    common = sorted(set(histories[target_id]) & set(histories[neighbor_id]))
    q21_rows = []
    for movie_id in common:
        q21_rows.append({
            "TargetUserID": target_id,
            "NeighborUserID": neighbor_id,
            "MovieID": movie_id,
            "TargetRating": histories[target_id][movie_id],
            "NeighborRating": histories[neighbor_id][movie_id],
            "TargetUserMean": means[target_id],
            "NeighborUserMean": means[neighbor_id],
            "CommonItems": int(pair.CommonItems),
            "RawCosine": pair["Raw Cosine"],
            "MeanCenteredCosine": pair["Mean-Centered Cosine"],
            "Pearson": pair.Pearson,
        })
    numeric_rows = q21_rows[:10]

    # Select one target whose top-10 identities differ across similarity methods.
    selected_target = None
    for target in changes.TargetUserID.drop_duplicates().tolist():
        rows = top10[top10.TargetUserID == target]
        lists = {
            method: rows[rows.Method == method].sort_values("Rank").NeighborUserID.tolist()
            for method in METHODS
        }
        if any(lists[a] != lists[b] for i, a in enumerate(METHODS) for b in METHODS[i + 1:]):
            selected_target = int(target)
            break
    if selected_target is None:
        selected_target = int(top10.TargetUserID.iloc[0])

    top10[top10.TargetUserID == selected_target].sort_values(
        ["Method", "Rank"]
    ).to_csv(OUT / "selected_target_top10_method_comparison.csv", index=False)

    # Add a second or third numerical pair that demonstrates ranking changes.
    rank_cases = []
    for target in changes.TargetUserID.drop_duplicates().tolist():
        frame = top10[top10.TargetUserID == target]
        appearances = frame.groupby("NeighborUserID").Method.nunique()
        candidates = appearances[(appearances > 0) & (appearances < len(METHODS))]
        if len(candidates):
            target = int(target)
            neighbor = int(candidates.index[0])
            rank_cases.append((target, neighbor))
        if len(rank_cases) >= 2:
            break

    for case_no, (u, v) in enumerate(rank_cases, start=2):
        sim = similarities[
            (similarities.TargetUserID == u)
            & (similarities.NeighborUserID == v)
        ].iloc[0]
        shared_items = sorted(set(histories[u]) & set(histories[v]))[:5]
        ranks = {}
        for method in METHODS:
            entry = top10[
                (top10.TargetUserID == u)
                & (top10.NeighborUserID == v)
                & (top10.Method == method)
            ]
            ranks[method] = int(entry.Rank.iloc[0]) if not entry.empty else "Not in top 10"
        for movie_id in shared_items:
            numeric_rows.append({
                "TargetUserID": u,
                "NeighborUserID": v,
                "MovieID": movie_id,
                "TargetRating": histories[u][movie_id],
                "NeighborRating": histories[v][movie_id],
                "TargetUserMean": means[u],
                "NeighborUserMean": means[v],
                "CommonItems": int(sim.CommonItems),
                "RawCosine": sim["Raw Cosine"],
                "MeanCenteredCosine": sim["Mean-Centered Cosine"],
                "Pearson": sim.Pearson,
                "RawCosineRank": ranks["Raw Cosine"],
                "MeanCenteredCosineRank": ranks["Mean-Centered Cosine"],
                "PearsonRank": ranks["Pearson"],
                "EvidenceCase": case_no,
            })

    pd.DataFrame(numeric_rows).to_csv(
        OUT / "similarity_ranking_numeric_examples.csv", index=False
    )

    # Recompute similarity sign/undefined counts for this exact split.
    sign_rows = []
    for method in METHODS:
        values = similarities[method]
        sign_rows.append({
            "Method": method,
            "UndefinedPairs": int(values.isna().sum()),
            "NegativePairs": int((values < 0).sum()),
            "PositivePairs": int((values > 0).sum()),
            "ZeroPairs": int((values == 0).sum()),
        })
    pd.DataFrame(sign_rows).to_csv(
        OUT / "similarity_sign_and_undefined_summary.csv", index=False
    )

    # Q2.2: use an actual matched test pair on which mean-centering is worse.
    pivot = baseline.pivot_table(
        index=["UserID", "MovieID", "ActualRating"],
        columns="Method", values="PredictedRating"
    ).reset_index()
    pivot = pivot.dropna(subset=["Raw Cosine", "Mean-Centered Cosine"])
    pivot["RawAbsError"] = abs(pivot["ActualRating"] - pivot["Raw Cosine"])
    pivot["CenteredAbsError"] = abs(
        pivot["ActualRating"] - pivot["Mean-Centered Cosine"]
    )
    pivot["CenteredMinusRawError"] = pivot["CenteredAbsError"] - pivot["RawAbsError"]
    worse = pivot[pivot.CenteredMinusRawError > 0].sort_values(
        "CenteredMinusRawError", ascending=False
    )
    q22 = worse.iloc[0] if not worse.empty else None
    if q22 is not None:
        pd.DataFrame([q22]).to_csv(OUT / "q2_2_mean_centering_counterexample.csv", index=False)

    # Q2.3: find an actual pair with different neighbor rankings but an identical
    # prediction across measures (usually due to clipping at the rating boundary).
    all_predictions = baseline.pivot_table(
        index=["UserID", "MovieID", "ActualRating"],
        columns="Method", values="PredictedRating"
    ).dropna(subset=METHODS).reset_index()
    all_predictions["PredictionSpread"] = (
        all_predictions[METHODS].max(axis=1) - all_predictions[METHODS].min(axis=1)
    )
    all_predictions = all_predictions.merge(
        changes[["TargetUserID"]].drop_duplicates(),
        left_on="UserID", right_on="TargetUserID", how="inner"
    )
    q23_candidates = all_predictions.sort_values("PredictionSpread")
    q23 = q23_candidates.iloc[0]
    pd.DataFrame([q23]).to_csv(OUT / "q2_3_same_prediction_different_rankings.csv", index=False)

    # Compare no discount with each method's validation-selected beta.
    improvement_rows = []
    for method in METHODS:
        beta = int(best_beta.loc[best_beta.Method == method, "Beta"].iloc[0])
        before = baseline[baseline.Method == method][
            ["UserID", "MovieID", "ActualRating", "PredictedRating"]
        ].rename(columns={"PredictedRating": "PredictionBefore"})
        after = discounted[
            (discounted.Method == method) & (discounted.Beta == beta)
        ][["UserID", "MovieID", "ActualRating", "PredictedRating"]].rename(
            columns={"PredictedRating": "PredictionAfter"}
        )
        merged = before.merge(
            after, on=["UserID", "MovieID", "ActualRating"], how="inner"
        )
        merged = merged.dropna(subset=["PredictionBefore", "PredictionAfter"])
        merged["AbsoluteErrorBefore"] = abs(
            merged.ActualRating - merged.PredictionBefore
        )
        merged["AbsoluteErrorAfter"] = abs(
            merged.ActualRating - merged.PredictionAfter
        )
        merged["ErrorImprovement"] = (
            merged.AbsoluteErrorBefore - merged.AbsoluteErrorAfter
        )
        for label, part in [
            ("Improved", merged.sort_values("ErrorImprovement", ascending=False).head(2)),
            ("Worsened", merged.sort_values("ErrorImprovement").head(2)),
        ]:
            for _, row in part.iterrows():
                improvement_rows.append({
                    "Method": method,
                    "ValidationSelectedBeta": beta,
                    "Case": label,
                    **row.to_dict(),
                })
    pd.DataFrame(improvement_rows).to_csv(
        OUT / "discount_improved_and_worsened_examples.csv", index=False
    )

    # Append data-grounded evidence to the conceptual question answers.
    q_lines = [
        "",
        "NUMERIC EVIDENCE FROM THE CURRENT FIXED SPLIT",
        "",
        (
            f"Q2.1 observed pair: target user {target_id} and neighbor {neighbor_id} "
            f"share {int(pair.CommonItems)} items. Raw cosine = {pair['Raw Cosine']:.3f}, "
            f"mean-centered cosine = {pair['Mean-Centered Cosine']:.3f}, and "
            f"Pearson = {pair.Pearson:.3f}. The common-item ratings are saved in "
            "similarity_ranking_numeric_examples.csv."
        ),
    ]
    if q22 is not None:
        q_lines.append(
            f"Q2.2 observed counterexample: target user {int(q22.UserID)}, item "
            f"{int(q22.MovieID)}, actual rating {q22.ActualRating:.0f}; raw-cosine "
            f"prediction {q22['Raw Cosine']:.4f} (absolute error {q22.RawAbsError:.4f}) "
            f"versus mean-centered prediction {q22['Mean-Centered Cosine']:.4f} "
            f"(absolute error {q22.CenteredAbsError:.4f}). Mean-centering therefore "
            "does not improve every individual prediction."
        )
    q_lines.append(
        f"Q2.3 observed example: user {int(q23.UserID)}, item {int(q23.MovieID)} "
        f"has predictions {q23['Raw Cosine']:.4f}, {q23['Mean-Centered Cosine']:.4f}, "
        f"and {q23['Pearson']:.4f} (spread {q23.PredictionSpread:.6f}) despite "
        "different top-neighbor rankings. This occurs when the different weighted "
        "evidence produces the same final estimate (including possible rating-boundary clipping)."
    )
    q_lines.append(
        "The file discount_improved_and_worsened_examples.csv contains actual test "
        "examples for each method using its validation-selected beta; test data was "
        "not used to choose beta."
    )
    with (OUT / "discussion_questions.txt").open("a", encoding="utf-8") as handle:
        handle.write("\n".join(q_lines) + "\n")

    print("Dynamic evidence generated from target users:", sorted(similarities.TargetUserID.unique().tolist()))
    print("Q2.1 pair:", target_id, neighbor_id, "overlap", int(pair.CommonItems),
          "raw", round(float(pair["Raw Cosine"]), 4), "Pearson", round(float(pair.Pearson), 4))
    print("Q2.3 prediction-spread example:", int(q23.UserID), int(q23.MovieID),
          round(float(q23.PredictionSpread), 6))


if __name__ == "__main__":
    main()
