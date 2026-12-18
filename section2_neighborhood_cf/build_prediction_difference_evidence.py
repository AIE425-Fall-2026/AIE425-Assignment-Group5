# AIE425 Assignment Group 5 | Ali Osama (223105550), Jana Mohamed (223103134), Farah Abdelaziz (223102501)
"""Create numeric explanations for User-Based vs Item-Based prediction differences."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
S2 = RES / "section2_part2"
S1 = RES / "section2_part1"
SH = RES / "shared"


def main():
    train = pd.read_csv(SH / "train_ratings.csv")
    diffs = pd.read_csv(S2 / "largest_user_item_prediction_differences.csv").head(10)
    user_sims = pd.read_csv(S1 / "all_user_similarities.csv")
    item_sims = pd.read_csv(S2 / "top10_similar_items_after_discount.csv")
    means = train.groupby("UserID").Rating.mean().to_dict()
    user_ratings = {int(u): dict(zip(g.MovieID.astype(int), g.Rating.astype(float)))
                    for u, g in train.groupby("UserID")}
    rows = []
    for case_no, x in enumerate(diffs.itertuples(index=False), 1):
        u, movie = int(x.UserID), int(x.MovieID)
        us = user_sims[(user_sims.TargetUserID == u) &
                       user_sims["Mean-Centered Cosine"].notna() &
                       (user_sims["Mean-Centered Cosine"] > 0)].copy()
        us = us[us.NeighborUserID.map(lambda nid: movie in user_ratings.get(int(nid), {}))]
        us = us.sort_values("Mean-Centered Cosine", ascending=False).head(40)
        user_details = []
        for n in us.itertuples(index=False):
            nid = int(n.NeighborUserID)
            if movie in user_ratings.get(nid, {}):
                user_details.append(
                    f"neighbor={nid},sim={getattr(n, '_4', float('nan')):.4f},rating={user_ratings[nid][movie]:.1f},mean={means[nid]:.3f}"
                )
        its = item_sims[item_sims.TargetItemID == movie].sort_values("Rank").head(10)
        item_details = []
        for n in its.itertuples(index=False):
            candidate = int(n.CandidateItemID)
            if candidate in user_ratings.get(u, {}):
                item_details.append(
                    f"item={candidate},adj_cos={n.AdjustedCosine:.4f},overlap={int(n.CommonRaters)},discounted={n.DiscountedSimilarity:.4f},user_rating={user_ratings[u][candidate]:.1f}"
                )
        rows.append({
            "Case": case_no, "UserID": u, "TargetMovieID": movie,
            "ActualRating": x.ActualRating,
            "UserBasedPrediction": x.PredictedRating_User,
            "ItemBasedPrediction": x.PredictedRating_Item,
            "AbsolutePredictionDifference": x.AbsolutePredictionDifference,
            "UserBasedNeighborsUsed": x.NeighborsUsed_User,
            "ItemBasedNeighborsUsed": x.NeighborsUsed_Item,
            "TargetUserTrainingMean": means[u],
            "UserBasedContributingNeighbors": " | ".join(user_details),
            "ItemBasedRatedSimilarItems": " | ".join(item_details),
            "Interpretation": "User-based uses other users who rated the target movie; item-based uses similar movies rated by this target user. The different evidence sets and neighborhood sizes explain why predictions can diverge."
        })
    pd.DataFrame(rows).to_csv(S2 / "prediction_difference_case_evidence.csv", index=False)
    print("Saved numeric explanation for", len(rows), "prediction-difference cases")


if __name__ == "__main__":
    main()
