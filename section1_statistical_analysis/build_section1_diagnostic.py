"""
AIE425 Intelligent Recommender Systems - Assignment 1
Section 1: Diagnostic conclusion (whole-group deliverable)
Students: Ali Osama (223105550), Jana Mohamed (223103134),
          Farah Abdelaziz (223102501)

This script only READS the saved results of Section 1 Part 1 and Part 2
and turns them into a short diagnostic conclusion. Run it after both parts.
"""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PART1_DIR = PROJECT_ROOT / "results" / "section1_part1"
PART2_DIR = PROJECT_ROOT / "results" / "section1_part2"

OUTPUT_FILE = PART2_DIR / "section1_diagnostic_conclusion.txt"
BETA_FILE = PART2_DIR / "beta_overlap_coverage.csv"

# Significance-weighting thresholds that Section 2 will test (PDF page 6)
CANDIDATE_BETAS = [5, 10, 20, 40]
HIGH_COSINE_LIMIT = 0.90
LOW_OVERLAP_LIMIT = 3
TOP_K = 10  # neighbourhood size used for the top-10 neighbour lists


def load_inputs():
    files = {
        "matrix": PART1_DIR / "matrix_statistics.csv",
        "profile": PART1_DIR / "dataset_profile_full_vs_train.csv",
        "distribution": PART1_DIR / "rating_distribution.csv",
        "categories": PART1_DIR / "user_categories.csv",
        "users": PART1_DIR / "user_statistics.csv",
        "items": PART1_DIR / "item_statistics.csv",
        "top_items": PART1_DIR / "top_10_percent_items.csv",
        "correlations": PART1_DIR / "activity_vs_average_correlations.csv",
        "pairs": PART2_DIR / "all_pair_similarities.csv",
        "targets": PROJECT_ROOT / "results" / "shared" / "target_users.csv"
    }

    missing = [path.name for path in files.values() if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "Missing Section 1 results: " + ", ".join(missing) + ". "
            "Run part1_rating_analysis.py and part2_corating_reliability.py first."
        )

    return {name: pd.read_csv(path) for name, path in files.items()}


def calculate_beta_coverage(pairs, targets):
    """For each beta: how many target-neighbour pairs have at least beta
    co-rated items, so that significance weighting gives them full weight."""
    per_target_counts = pairs.groupby("TargetUser")["CoRatedItems"]
    tiers = targets.set_index("UserID")["ActivityTier"]
    rows = []

    for beta in CANDIDATE_BETAS:
        neighbours_per_target = per_target_counts.apply(
            lambda values, b=beta: int((values >= b).sum())
        )

        short_targets = neighbours_per_target[neighbours_per_target < TOP_K]

        rows.append({
            "Beta": beta,
            "PercentPairsWithOverlapAtLeastBeta":
                100 * (pairs["CoRatedItems"] >= beta).mean(),
            "MeanNeighboursPerTarget": neighbours_per_target.mean(),
            "MinNeighboursForAnyTarget": neighbours_per_target.min(),
            "MaxNeighboursForAnyTarget": neighbours_per_target.max(),
            "TargetsWithFewerThanTopKNeighbours": len(short_targets),
            "ThoseTargetsInLowActivityTier": int(
                (tiers.reindex(short_targets.index) == "Low").sum()
            )
        })

    return pd.DataFrame(rows)


def build_conclusion(data, beta_table):
    matrix = data["matrix"].iloc[0]
    profile = data["profile"].set_index("Dataset")
    full = profile.iloc[0]
    distribution = data["distribution"]
    categories = data["categories"].set_index("RaterCategory")
    users = data["users"]
    items = data["items"]
    top_items = data["top_items"]
    correlations = data["correlations"]
    pairs = data["pairs"]

    valid = pairs.dropna(subset=["RawCosine"])

    # rating distribution facts
    peak = distribution.loc[distribution["Count"].idxmax()]
    mean_rating = (
        (distribution["Rating"] * distribution["Count"]).sum()
        / distribution["Count"].sum()
    )
    share_4_5 = distribution.loc[
        distribution["Rating"] >= 4, "Percentage"
    ].sum()

    # activity concentration
    top_item_share = 100 * top_items["RatingCount"].sum() / matrix["ObservedRatings"]
    sorted_users = users["RatingCount"].sort_values(ascending=False)
    top_user_count = int(np.ceil(0.10 * len(sorted_users)))
    top_user_share = 100 * sorted_users.head(top_user_count).sum() / matrix["ObservedRatings"]
    rare_items = int((items["RatingCount"] < 10).sum())

    # raw cosine behaviour
    single = valid[valid["CoRatedItems"] == 1]
    best_per_target = valid.sort_values(
        ["TargetUser", "RawCosine"], ascending=[True, False]
    ).groupby("TargetUser").head(1)
    best_with_few = int((best_per_target["CoRatedItems"] <= LOW_OVERLAP_LIMIT).sum())

    spearman_activity = correlations["Value"].iloc[1]

    beta = beta_table.set_index("Beta")

    lines = []

    lines.append("SECTION 1 - DIAGNOSTIC CONCLUSION")
    lines.append(
        "Dataset characteristics most likely to affect the Section 2 and Section 3 "
        "experiments. All numbers are computed from the saved Section 1 results; "
        "statements about future effects are expectations to be tested, not results."
    )

    lines.append("")
    lines.append("1. HIGH SPARSITY AND VERY SMALL OVERLAPS")
    lines.append(
        f"The full cleaned dataset has {int(full['Users'])} users, {int(full['Items'])} items "
        f"and {int(full['ObservedRatings'])} ratings (density {full['Density']:.2f}%, "
        f"sparsity {full['Sparsity']:.2f}%). The experiments learn from the training split "
        f"only: {int(matrix['ObservedRatings'])} ratings, density {matrix['Density']:.2f}%, "
        f"sparsity {matrix['Sparsity']:.2f}%. Between a target user and a candidate "
        f"neighbour the mean overlap is {pairs['CoRatedItems'].mean():.2f} co-rated items "
        f"(median {pairs['CoRatedItems'].median():.0f}); "
        f"{100 * (pairs['CoRatedItems'] == 0).mean():.2f}% of pairs share no item at all, "
        f"so their similarity is undefined. Expectation: many requested predictions will "
        f"have few usable neighbours, so coverage must always be reported next to MAE and RMSE."
    )

    lines.append("")
    lines.append("2. RAW COSINE IS SATURATED AND MISLEADING AT LOW OVERLAP")
    lines.append(
        f"The mean raw cosine is {valid['RawCosine'].mean():.3f} and "
        f"{100 * (valid['RawCosine'] >= HIGH_COSINE_LIMIT).mean():.1f}% of the defined pairs "
        f"have raw cosine >= {HIGH_COSINE_LIMIT}, because all ratings are positive. All "
        f"{len(single)} pairs with a single co-rated item have cosine exactly "
        f"{single['RawCosine'].min():.1f}, and for {best_with_few} of "
        f"{best_per_target['TargetUser'].nunique()} target users the highest-cosine neighbour "
        f"has at most {LOW_OVERLAP_LIMIT} co-rated items. Expectation: raw-cosine neighbourhoods "
        f"will be dominated by users with almost no shared evidence, so mean-centered "
        f"similarities and significance weighting must be tested against it."
    )

    lines.append("")
    lines.append("3. USER RATING BIAS")
    lines.append(
        f"The rating distribution is skewed towards high values: rating {int(peak['Rating'])} "
        f"is the most frequent ({peak['Percentage']:.2f}%), {share_4_5:.2f}% of ratings are 4 "
        f"or 5 and the global mean is {mean_rating:.2f}. Users differ systematically in "
        f"level: {categories.loc['Strict', 'UserPercentage']:.2f}% are Strict "
        f"(mean average {categories.loc['Strict', 'AverageRating']:.2f}), "
        f"{categories.loc['Moderate', 'UserPercentage']:.2f}% Moderate and "
        f"{categories.loc['Generous', 'UserPercentage']:.2f}% Generous "
        f"(mean average {categories.loc['Generous', 'AverageRating']:.2f}); user averages range from "
        f"{users['AverageRating'].min():.2f} to {users['AverageRating'].max():.2f}. "
        f"Expectation: methods that remove the user mean (mean-centered cosine, Pearson, "
        f"adjusted cosine) are the natural candidates, and a clustering based only on "
        f"average rating would group users by rating level, not by taste."
    )

    lines.append("")
    lines.append("4. UNEVEN ACTIVITY (LONG TAIL)")
    lines.append(
        f"User activity ranges from {int(users['RatingCount'].min())} to "
        f"{int(users['RatingCount'].max())} training ratings (median "
        f"{users['RatingCount'].median():.0f}); the top 10% most active users provide "
        f"{top_user_share:.2f}% of all training ratings. The top 10% most rated items "
        f"receive {top_item_share:.2f}% of the ratings, while {rare_items} items "
        f"({100 * rare_items / len(items):.1f}%) have fewer than 10 training ratings. "
        f"More active users also tend to give slightly lower averages (Spearman "
        f"{spearman_activity:.3f}, a weak relationship). Expectation: item-based and "
        f"popular-item results will differ from those for rarely rated items, and "
        f"activity (log-scaled) is a meaningful clustering feature."
    )

    lines.append("")
    lines.append("5. WHICH SIGNIFICANCE-WEIGHTING THRESHOLDS ARE MEANINGFUL")
    lines.append(
        "Share of target-candidate pairs with at least beta co-rated items (full "
        "weight under significance weighting), and the number of such candidate "
        "neighbours per target user:"
    )
    for b in CANDIDATE_BETAS:
        lines.append(
            f"  beta = {b}: {beta.loc[b, 'PercentPairsWithOverlapAtLeastBeta']:.2f}% of pairs; "
            f"{beta.loc[b, 'MeanNeighboursPerTarget']:.0f} neighbours per target on average "
            f"(minimum {int(beta.loc[b, 'MinNeighboursForAnyTarget'])}, "
            f"maximum {int(beta.loc[b, 'MaxNeighboursForAnyTarget'])}); "
            f"{int(beta.loc[b, 'TargetsWithFewerThanTopKNeighbours'])} of "
            f"{len(data['targets'])} targets have fewer than {TOP_K} such neighbours "
            f"({int(beta.loc[b, 'ThoseTargetsInLowActivityTier'])} of them in the Low-activity tier)."
        )

    largest = max(CANDIDATE_BETAS)
    lines.append(
        f"All four values lie inside the observed overlap range (maximum overlap "
        f"{int(pairs['CoRatedItems'].max())}), so none is excluded a priori. A larger beta "
        f"is expected to trade coverage for reliability: at beta = {largest}, "
        f"{int(beta.loc[largest, 'TargetsWithFewerThanTopKNeighbours'])} of "
        f"{len(data['targets'])} targets have fewer than {TOP_K} full-weight candidates. "
        f"Neighbours with smaller overlap are down-weighted, not removed, so the actual "
        f"effect on accuracy and coverage must be measured in Section 2."
    )

    lines.append("")
    lines.append("CONCLUSION")
    lines.append(
        "The dataset is sparse, positively skewed, biased by user rating level and strongly "
        "unequal in activity. The main risk for neighbourhood methods is that the most "
        "similar-looking neighbours are those with the least evidence. Sections 2 and 3 "
        "must therefore be judged on MAE and RMSE together with coverage, with a "
        "consistent set of evaluated test pairs, and any claimed improvement must be "
        "supported by the measured results of those sections."
    )

    return "\n".join(lines)


def main():
    data = load_inputs()

    beta_table = calculate_beta_coverage(data["pairs"], data["targets"])
    beta_table.to_csv(BETA_FILE, index=False)

    conclusion = build_conclusion(data, beta_table)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        file.write(conclusion + "\n")

    print()
    print(conclusion)
    print("\nSaved results to:", PART2_DIR)


if __name__ == "__main__":
    main()