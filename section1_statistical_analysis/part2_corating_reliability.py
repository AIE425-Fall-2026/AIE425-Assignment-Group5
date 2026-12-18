"""
AIE425 Intelligent Recommender Systems - Assignment 1
Section 1, Part 2: Co-Rating Evidence and Similarity Reliability
Student: Jana Mohamed | Student ID: 223103134
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.sparse import csr_matrix

STUDENT_NAME = "Jana Mohamed"
STUDENT_ID = "223103134"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHARED_DIR = PROJECT_ROOT / "results" / "shared"
OUTPUT_DIR = PROJECT_ROOT / "results" / "section1_part2"

TRAIN_FILE = SHARED_DIR / "train_ratings.csv"
TARGET_FILE = SHARED_DIR / "target_users.csv"

LOW_OVERLAP_LIMIT = 3
HIGH_OVERLAP_LIMIT = 10
HIGH_COSINE_LIMIT = 0.90
LOW_JACCARD_LIMIT = 0.10

# Task 7: "high agreement" must be more than a high raw cosine, because
# 91% of all pairs have raw cosine >= 0.90 in this dataset.
HIGH_AGREEMENT_MIN_COMMON = 10
HIGH_AGREEMENT_MAX_DIFFERENCE = 0.5
LOW_RELATIVE_OVERLAP_LIMIT = 0.10

OVERLAP_BINS = [(1, 1), (2, 2), (3, 3), (4, 9), (10, 19), (20, 49), (50, None)]


def load_data():
    if not TRAIN_FILE.exists() or not TARGET_FILE.exists():
        raise FileNotFoundError(
            "Shared data is missing. Run utils/prepare_dataset.py first."
        )

    ratings = pd.read_csv(TRAIN_FILE)
    targets = pd.read_csv(TARGET_FILE)

    required = {"UserID", "MovieID", "Rating"}
    if not required.issubset(ratings.columns):
        raise ValueError("Training data must contain UserID, MovieID and Rating.")
    if "UserID" not in targets.columns:
        raise ValueError("Target users file must contain UserID.")

    ratings = ratings.dropna(subset=["UserID", "MovieID", "Rating"]).copy()
    ratings["UserID"] = ratings["UserID"].astype(int)
    ratings["MovieID"] = ratings["MovieID"].astype(int)
    ratings["Rating"] = ratings["Rating"].astype(float)

    if ratings.duplicated(["UserID", "MovieID"]).any():
        raise ValueError("Duplicate user-item ratings were found.")
    if not ratings["Rating"].between(1, 5).all():
        raise ValueError("Ratings must be between 1 and 5.")

    target_users = targets["UserID"].astype(int).tolist()
    missing = set(target_users) - set(ratings["UserID"])
    if missing:
        raise ValueError(f"Target users missing from training data: {sorted(missing)}")

    return ratings, target_users


def build_user_item_matrices(ratings):
    user_ids = np.sort(ratings["UserID"].unique())
    item_ids = np.sort(ratings["MovieID"].unique())
    user_index = {int(user_id): i for i, user_id in enumerate(user_ids)}

    rows = ratings["UserID"].map(user_index).to_numpy()
    cols = pd.Categorical(ratings["MovieID"], categories=item_ids).codes
    values = ratings["Rating"].to_numpy(dtype=float)

    rating_matrix = csr_matrix(
        (values, (rows, cols)),
        shape=(len(user_ids), len(item_ids)),
        dtype=np.float64
    )

    presence = rating_matrix.copy()
    presence.data = np.ones_like(presence.data)
    return user_ids, item_ids, user_index, rating_matrix, presence


def calculate_target_pairs(ratings, target_users):
    user_ids, item_ids, user_index, rating_matrix, presence = (
        build_user_item_matrices(ratings)
    )

    counts = np.asarray(presence.sum(axis=1)).ravel().astype(int)
    # The assignment requires at least 20 training ratings for target users,
    # but does not impose this threshold on candidate neighbors. Include every
    # user with at least one observed training rating; users with no history
    # cannot occur in the training-user index.
    eligible_indices = np.flatnonzero(counts >= 1)
    target_indices = np.array([user_index[user] for user in target_users], dtype=int)

    target_presence = presence[target_indices]
    target_ratings = rating_matrix[target_indices]
    eligible_presence = presence[eligible_indices]
    eligible_ratings = rating_matrix[eligible_indices]

    overlap = (target_presence @ eligible_presence.T).toarray().astype(int)
    dot_products = (target_ratings @ eligible_ratings.T).toarray()

    target_squared = target_ratings.copy()
    target_squared.data **= 2
    eligible_squared = eligible_ratings.copy()
    eligible_squared.data **= 2

    target_squared_on_common = (target_squared @ eligible_presence.T).toarray()
    neighbor_squared_on_common = (target_presence @ eligible_squared.T).toarray()
    denominators = np.sqrt(
        np.maximum(target_squared_on_common, 0.0)
        * np.maximum(neighbor_squared_on_common, 0.0)
    )

    cosine = np.divide(
        dot_products,
        denominators,
        out=np.full_like(dot_products, np.nan, dtype=float),
        where=(overlap > 0) & (denominators > 0)
    )

    target_counts = counts[target_indices]
    eligible_counts = counts[eligible_indices]
    union = target_counts[:, None] + eligible_counts[None, :] - overlap
    jaccard = np.divide(
        overlap,
        union,
        out=np.zeros_like(overlap, dtype=float),
        where=union > 0
    )

    records = []
    for i, target_id in enumerate(target_users):
        for j, neighbor_index in enumerate(eligible_indices):
            neighbor_id = int(user_ids[neighbor_index])
            if neighbor_id == target_id:
                continue

            records.append({
                "TargetUser": int(target_id),
                "NeighborUser": neighbor_id,
                "CoRatedItems": int(overlap[i, j]),
                "TargetRatedItems": int(target_counts[i]),
                "NeighborRatedItems": int(eligible_counts[j]),
                "UnionItems": int(union[i, j]),
                "RawCosine": float(cosine[i, j]) if np.isfinite(cosine[i, j]) else np.nan,
                "Jaccard": float(jaccard[i, j]),
                "OverlapOfSmallerHistory": (
                    float(overlap[i, j] / min(target_counts[i], eligible_counts[j]))
                    if min(target_counts[i], eligible_counts[j]) > 0 else 0.0
                )
            })

    results = pd.DataFrame(records)
    return results


def select_pair_examples(results, ratings):
    valid = results.dropna(subset=["RawCosine"])

    low_overlap = valid[
        (valid["CoRatedItems"] <= LOW_OVERLAP_LIMIT) &
        (valid["RawCosine"] >= HIGH_COSINE_LIMIT)
    ].sort_values(["RawCosine", "CoRatedItems"], ascending=[False, True])

    larger_overlap = valid[
        valid["CoRatedItems"] >= HIGH_OVERLAP_LIMIT
    ].sort_values(["CoRatedItems", "RawCosine"], ascending=[False, False])

    high_cosine_low_jaccard = valid[
        (valid["RawCosine"] >= HIGH_COSINE_LIMIT) &
        (valid["Jaccard"] <= LOW_JACCARD_LIMIT)
    ].sort_values(["Jaccard", "RawCosine"], ascending=[True, False])

    candidates = valid[
        (valid["CoRatedItems"] >= HIGH_AGREEMENT_MIN_COMMON) &
        (valid["RawCosine"] >= HIGH_COSINE_LIMIT) &
        (valid["OverlapOfSmallerHistory"] <= LOW_RELATIVE_OVERLAP_LIMIT)
    ]

    candidates = add_mean_absolute_difference(candidates, ratings)

    # one example per target user, strongest agreement first
    high_agreement_low_relative_overlap = candidates[
        candidates["MeanAbsRatingDifference"] <= HIGH_AGREEMENT_MAX_DIFFERENCE
    ].sort_values(
        ["MeanAbsRatingDifference", "CoRatedItems"],
        ascending=[True, False]
    ).groupby("TargetUser").head(1).sort_values(
        ["MeanAbsRatingDifference", "CoRatedItems"],
        ascending=[True, False]
    )

    return (
        low_overlap,
        larger_overlap,
        high_cosine_low_jaccard,
        high_agreement_low_relative_overlap
    )


def add_mean_absolute_difference(pairs, ratings):
    """Average |rating difference| on the common items of each pair."""
    histories = {}

    for user_id, group in ratings.groupby("UserID"):
        ordered = group.sort_values("MovieID")
        histories[user_id] = (
            ordered["MovieID"].to_numpy(),
            ordered["Rating"].to_numpy()
        )

    differences = []

    for target, neighbor in zip(pairs["TargetUser"], pairs["NeighborUser"]):
        movies_a, ratings_a = histories[target]
        movies_b, ratings_b = histories[neighbor]

        _, index_a, index_b = np.intersect1d(
            movies_a, movies_b,
            assume_unique=True,
            return_indices=True
        )

        differences.append(
            np.abs(ratings_a[index_a] - ratings_b[index_b]).mean()
        )

    pairs = pairs.copy()
    pairs["MeanAbsRatingDifference"] = differences
    return pairs


def cosine_of(vector_a, vector_b):
    a = np.asarray(vector_a, dtype=float)
    b = np.asarray(vector_b, dtype=float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def summarize_cosine_by_overlap(results):
    """How raw cosine behaves as the number of co-rated items grows."""
    valid = results.dropna(subset=["RawCosine"])
    rows = []

    for low, high in OVERLAP_BINS:
        mask = valid["CoRatedItems"] >= low

        if high is not None:
            mask &= valid["CoRatedItems"] <= high

        subset = valid[mask]

        if low == high:
            label = f"{low}"
        elif high is None:
            label = f"{low}+"
        else:
            label = f"{low}-{high}"

        rows.append({
            "CoRatedItems": label,
            "Pairs": len(subset),
            "MeanRawCosine": subset["RawCosine"].mean(),
            "MinRawCosine": subset["RawCosine"].min(),
            "PercentCosineEqualsOne": 100 * np.isclose(
                subset["RawCosine"], 1.0, atol=1e-12
            ).mean(),
            "MeanJaccard": subset["Jaccard"].mean()
        })

    return pd.DataFrame(rows)


def analyze_cosine_jaccard_relationship(results):
    """Task 6: do high cosine and high Jaccard occur together?
    High = top 25% of each measure (a fixed 0.5 Jaccard cut-off is
    impossible here because the largest Jaccard is below 0.3)."""
    valid = results.dropna(subset=["RawCosine"])

    cosine_cut = valid["RawCosine"].quantile(0.75)
    jaccard_cut = valid["Jaccard"].quantile(0.75)

    high_cosine = valid["RawCosine"] >= cosine_cut
    high_jaccard = valid["Jaccard"] >= jaccard_cut
    both = int((high_cosine & high_jaccard).sum())

    measures = {
        "DefinedCosinePairs": len(valid),
        "HighCosineCutoff_Top25Percent": cosine_cut,
        "HighJaccardCutoff_Top25Percent": jaccard_cut,
        "PairsHighCosine": int(high_cosine.sum()),
        "PairsHighJaccard": int(high_jaccard.sum()),
        "PairsHighOnBoth": both,
        "ShareOfHighCosinePairsAlsoHighJaccard": both / high_cosine.sum(),
        "ShareOfAllPairsHighJaccard": float(high_jaccard.mean()),
        "MaxJaccard": float(results["Jaccard"].max()),
        "SpearmanCosineVsJaccard": stats.spearmanr(
            valid["RawCosine"], valid["Jaccard"]
        )[0],
        "SpearmanCosineVsCoRated": stats.spearmanr(
            valid["RawCosine"], valid["CoRatedItems"]
        )[0],
        "SpearmanJaccardVsCoRated": stats.spearmanr(
            valid["Jaccard"], valid["CoRatedItems"]
        )[0]
    }

    return pd.DataFrame({
        "Measure": list(measures),
        "Value": [float(v) for v in measures.values()]
    })


def build_counterexamples(results, examples):
    """Five documented counterexamples (real pairs; the last one is the
    small synthetic case from Q1.6 with its exact numbers)."""
    low, _, low_jaccard, relative = examples
    valid = results.dropna(subset=["RawCosine"])
    rows = []

    if not low.empty:
        pair = low.iloc[0]
        rows.append({
            "ID": "CE1",
            "Counterexample": "Perfect raw cosine from a single co-rated item",
            "TargetUser": int(pair["TargetUser"]),
            "NeighborUser": int(pair["NeighborUser"]),
            "CoRatedItems": int(pair["CoRatedItems"]),
            "RawCosine": pair["RawCosine"],
            "Jaccard": pair["Jaccard"]
        })

        same_target = valid[
            valid["TargetUser"] == pair["TargetUser"]
        ].sort_values("CoRatedItems", ascending=False).iloc[0]

        rows.append({
            "ID": "CE2",
            "Counterexample": "Same target, far more co-rated items, LOWER cosine",
            "TargetUser": int(same_target["TargetUser"]),
            "NeighborUser": int(same_target["NeighborUser"]),
            "CoRatedItems": int(same_target["CoRatedItems"]),
            "RawCosine": same_target["RawCosine"],
            "Jaccard": same_target["Jaccard"]
        })

    if not low_jaccard.empty:
        pair = low_jaccard.iloc[0]
        rows.append({
            "ID": "CE3",
            "Counterexample": "Cosine 1.0 but very low Jaccard",
            "TargetUser": int(pair["TargetUser"]),
            "NeighborUser": int(pair["NeighborUser"]),
            "CoRatedItems": int(pair["CoRatedItems"]),
            "RawCosine": pair["RawCosine"],
            "Jaccard": pair["Jaccard"]
        })

    if not relative.empty:
        pair = relative.iloc[0]
        rows.append({
            "ID": "CE4",
            "Counterexample": (
                "Close agreement on common items (mean |difference| = "
                f"{pair['MeanAbsRatingDifference']:.2f}) but only "
                f"{100 * pair['OverlapOfSmallerHistory']:.1f}% of the "
                "smaller history overlaps"
            ),
            "TargetUser": int(pair["TargetUser"]),
            "NeighborUser": int(pair["NeighborUser"]),
            "CoRatedItems": int(pair["CoRatedItems"]),
            "RawCosine": pair["RawCosine"],
            "Jaccard": pair["Jaccard"]
        })

    before = cosine_of([5, 1], [5, 1])
    after = cosine_of([5, 1, 5], [5, 1, 1])
    rows.append({
        "ID": "CE5",
        "Counterexample": (
            f"Adding a third co-rated item lowers cosine from {before:.3f} "
            f"(A=[5,1], B=[5,1]) to {after:.3f} (A=[5,1,5], B=[5,1,1])"
        ),
        "TargetUser": np.nan,
        "NeighborUser": np.nan,
        "CoRatedItems": 3,
        "RawCosine": after,
        "Jaccard": np.nan
    })

    return pd.DataFrame(rows)


def create_scatter_plot(results):
    valid = results.dropna(subset=["RawCosine"])
    low = valid[valid["CoRatedItems"] <= LOW_OVERLAP_LIMIT]
    medium = valid[
        (valid["CoRatedItems"] > LOW_OVERLAP_LIMIT) &
        (valid["CoRatedItems"] < HIGH_OVERLAP_LIMIT)
    ]
    high = valid[valid["CoRatedItems"] >= HIGH_OVERLAP_LIMIT]

    plt.figure(figsize=(10, 6))
    # high overlap is drawn first and low overlap last, so the small
    # low-overlap group is not hidden behind the large groups
    plt.scatter(high["CoRatedItems"], high["RawCosine"], label="High overlap (>= 10)", alpha=0.35, s=14)
    plt.scatter(medium["CoRatedItems"], medium["RawCosine"], label="Medium overlap (4-9)", alpha=0.45, s=14)
    plt.scatter(low["CoRatedItems"], low["RawCosine"], label="Low overlap (<= 3)", alpha=0.65, s=14)
    plt.xlabel("Number of Co-Rated Items")
    plt.ylabel("Raw Cosine Similarity")
    plt.title("Raw Cosine Similarity versus Co-Rating Evidence")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "cosine_vs_overlap.png", dpi=300)
    plt.close()


def save_results(results, examples):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_DIR / "all_pair_similarities.csv", index=False)

    names = [
        "low_overlap_high_cosine.csv",
        "larger_overlap_pairs.csv",
        "high_cosine_low_jaccard.csv",
        "high_agreement_low_relative_overlap.csv"
    ]
    for frame, filename in zip(examples, names):
        frame.head(5).to_csv(OUTPUT_DIR / filename, index=False)

    summary = pd.DataFrame([{
        "EligibleTargetNeighborPairs": len(results),
        "ZeroOverlapPairs": int((results["CoRatedItems"] == 0).sum()),
        "PairsWithDefinedCosine": int(results["RawCosine"].notna().sum()),
        "MeanCoRatedItemsIncludingZeroOverlap": float(results["CoRatedItems"].mean()),
        "MeanRawCosineDefinedPairs": float(results["RawCosine"].mean()),
        "MeanJaccardAllPairs": float(results["Jaccard"].mean())
    }])
    summary.to_csv(OUTPUT_DIR / "co_rating_summary.csv", index=False)


def build_discussion(
    results,
    examples,
    bin_table,
    relationship,
    counterexamples
):
    """Interpretation of every task, Q1.4 - Q1.6 and the counterexamples.
    Every number in the text is computed here, none is typed by hand."""
    low, larger, low_jaccard, relative = [frame.head(5) for frame in examples]
    valid = results.dropna(subset=["RawCosine"])
    rel = relationship.set_index("Measure")["Value"]
    bins = bin_table.set_index("CoRatedItems")

    neighbours_per_target = len(results) // results["TargetUser"].nunique()
    zero_pairs = int((results["CoRatedItems"] == 0).sum())
    high_cosine_share = 100 * (valid["RawCosine"] >= HIGH_COSINE_LIMIT).mean()
    single = valid[valid["CoRatedItems"] == 1]

    best_per_target = valid.sort_values(
        ["TargetUser", "RawCosine"], ascending=[True, False]
    ).groupby("TargetUser").head(1)
    best_with_few = int((best_per_target["CoRatedItems"] <= LOW_OVERLAP_LIMIT).sum())

    large_pairs = valid[valid["CoRatedItems"] >= 30]

    lines = []

    lines.append("TASK 1 - CO-RATING COUNTS")
    lines.append(
        f"{len(results)} target-neighbour pairs were examined "
        f"({results['TargetUser'].nunique()} target users x {neighbours_per_target} "
        f"candidate neighbours with at least one observed training rating). "
        f"{zero_pairs} pairs ({100 * zero_pairs / len(results):.2f}%) share no item, "
        f"so their cosine is undefined (kept as missing, never as zero). The mean "
        f"overlap is {results['CoRatedItems'].mean():.2f} items (median "
        f"{results['CoRatedItems'].median():.0f}, 90th percentile "
        f"{results['CoRatedItems'].quantile(0.90):.0f})."
    )

    lines.append("")
    lines.append("TASK 2 - SMALL OVERLAP BUT HIGH RAW COSINE")
    lines.append(
        f"{int(((valid['CoRatedItems'] <= LOW_OVERLAP_LIMIT) & (valid['RawCosine'] >= HIGH_COSINE_LIMIT)).sum())} "
        f"pairs have at most {LOW_OVERLAP_LIMIT} co-rated items and raw cosine >= "
        f"{HIGH_COSINE_LIMIT}. All {len(single)} pairs with exactly one co-rated item "
        f"have a raw cosine of exactly {single['RawCosine'].min():.1f}, because "
        f"for a single common item the cosine is always 1 whatever the two ratings are "
        f"(a rating of 1 and a rating of 5 give cosine 1.0). A high cosine from so little "
        f"evidence is not trustworthy."
    )

    lines.append("")
    lines.append("TASK 3 - PAIRS WITH SUBSTANTIALLY LARGER OVERLAP")
    lines.append(
        f"The five largest-overlap pairs share {larger['CoRatedItems'].min()} to "
        f"{larger['CoRatedItems'].max()} items. Their raw cosine is "
        f"{larger['RawCosine'].min():.3f} to {larger['RawCosine'].max():.3f}, i.e. LOWER than "
        f"the 1.000 of the single-item pairs, and their Jaccard is "
        f"{larger['Jaccard'].min():.3f} to {larger['Jaccard'].max():.3f}. More evidence "
        f"gives a smaller but far more reliable similarity."
    )

    lines.append("")
    lines.append("TASK 5 - INTERPRETATION OF THE SCATTER PLOT (cosine_vs_overlap.png)")
    lines.append(
        f"Mean raw cosine falls as overlap grows: {bins.loc['1', 'MeanRawCosine']:.3f} at 1 "
        f"co-rated item, {bins.loc['4-9', 'MeanRawCosine']:.3f} at 4-9, "
        f"{bins.loc['20-49', 'MeanRawCosine']:.3f} at 20-49 and "
        f"{bins.loc['50+', 'MeanRawCosine']:.3f} at 50 or more (Spearman between cosine and "
        f"overlap = {rel['SpearmanCosineVsCoRated']:.3f}). The plot has a funnel shape: "
        f"at low overlap cosine ranges from {valid[valid['CoRatedItems'] <= LOW_OVERLAP_LIMIT]['RawCosine'].min():.2f} up to 1.0, "
        f"at high overlap it concentrates near 0.95. Raw cosine of positive ratings is "
        f"inflated at low overlap, so the highest values come from the least evidence. "
        f"For {best_with_few} of {best_per_target['TargetUser'].nunique()} target users, "
        f"the single neighbour with the highest raw cosine has at most "
        f"{LOW_OVERLAP_LIMIT} co-rated items."
    )

    lines.append("")
    lines.append("TASK 4 AND TASK 6 - JACCARD AND ITS RELATION TO COSINE")
    lines.append(
        f"Jaccard = |common items| / |union of rated items|. Its maximum here is "
        f"{rel['MaxJaccard']:.3f}, so a fixed threshold such as 0.5 selects nothing; "
        f"'high' is therefore defined as the top 25% of each measure (cosine >= "
        f"{rel['HighCosineCutoff_Top25Percent']:.3f}, Jaccard >= "
        f"{rel['HighJaccardCutoff_Top25Percent']:.3f}). Of the "
        f"{int(rel['PairsHighCosine'])} high-cosine pairs only "
        f"{int(rel['PairsHighOnBoth'])} "
        f"({100 * rel['ShareOfHighCosinePairsAlsoHighJaccard']:.1f}%) are also high-Jaccard, "
        f"while {100 * rel['ShareOfAllPairsHighJaccard']:.1f}% of all pairs are high-Jaccard. "
        f"Spearman(cosine, Jaccard) = {rel['SpearmanCosineVsJaccard']:.3f} (negative), "
        f"whereas Spearman(Jaccard, overlap) = {rel['SpearmanJaccardVsCoRated']:.3f}. "
        f"So high cosine and high Jaccard do NOT necessarily occur together; here "
        f"they tend to move in opposite directions."
    )

    lines.append("")
    lines.append("TASK 7 - HIGH AGREEMENT BUT LOW OVERLAP RELATIVE TO FULL HISTORIES")
    lines.append(
        f"Raw cosine >= {HIGH_COSINE_LIMIT} holds for {high_cosine_share:.1f}% of all "
        f"defined pairs, so it cannot define 'high agreement'. Agreement is therefore "
        f"measured as a mean absolute rating difference on the common items of at most "
        f"{HIGH_AGREEMENT_MAX_DIFFERENCE}, with at least {HIGH_AGREEMENT_MIN_COMMON} common "
        f"items, raw cosine >= {HIGH_COSINE_LIMIT} and overlap of at most "
        f"{int(100 * LOW_RELATIVE_OVERLAP_LIMIT)}% of the smaller rating history "
        f"(one example per target user). {len(relative)} such pairs are saved: "
        f"{relative['CoRatedItems'].min()} to {relative['CoRatedItems'].max()} common items, "
        f"mean absolute difference {relative['MeanAbsRatingDifference'].min():.2f} to "
        f"{relative['MeanAbsRatingDifference'].max():.2f}, but only "
        f"{100 * relative['OverlapOfSmallerHistory'].min():.1f}% to "
        f"{100 * relative['OverlapOfSmallerHistory'].max():.1f}% of the smaller history "
        f"is shared. These users agree on a small part of their histories, which says "
        f"little about the rest."
    )

    common_ratings = np.array([5, 4, 3], dtype=float)
    dot = float(common_ratings @ common_ratings)
    norm_product = float(np.linalg.norm(common_ratings) * np.linalg.norm(common_ratings))
    jaccard_example = 3 / (50 + 60 - 3)

    lines.append("")
    lines.append("Q1.4 - COSINE 1.0 WITH VERY LOW JACCARD?")
    lines.append(
        f"Yes. Let A and B rate their three common items identically, [5, 4, 3]. "
        f"Cosine = (5*5 + 4*4 + 3*3) / (sqrt(50) * sqrt(50)) = {dot:.0f} / {norm_product:.0f} = "
        f"{dot / norm_product:.1f}. If A has rated 50 items and B 60, the union is "
        f"50 + 60 - 3 = 107 items and Jaccard = 3 / 107 = {jaccard_example:.3f}. More "
        f"generally, cosine is 1 whenever the two common-rating vectors are proportional, "
        f"which is always true for one common item. In the data, the "
        f"{len(single)} pairs with a single co-rated item all have cosine 1.0 and a mean "
        f"Jaccard of only {single['Jaccard'].mean():.4f} (maximum "
        f"{single['Jaccard'].max():.4f})."
    )

    beta = 10
    sim_a, n_a = 0.99, 3
    sim_b, n_b = 0.80, 30
    lines.append("")
    lines.append("Q1.5 - SHOULD THE NEIGHBOUR WITH 30 CO-RATINGS ALWAYS BE PREFERRED?")
    lines.append(
        f"No. More co-ratings give more evidence, but evidence is not agreement: a neighbour "
        f"with 30 common items can still disagree with the target, and one with 3 common "
        f"items can agree well. In this data, pairs with at least 30 co-rated items have "
        f"mean raw cosine {large_pairs['RawCosine'].mean():.3f} and minimum "
        f"{large_pairs['RawCosine'].min():.3f}, so large overlap does not guarantee a high "
        f"similarity either. A principled rule weights similarity by evidence: with "
        f"significance weighting DS = sim * min(n / beta, 1) and beta = {beta} "
        f"(illustrative similarity values), "
        f"A (sim {sim_a}, n = {n_a}) scores {sim_a * min(n_a / beta, 1):.3f} and "
        f"B (sim {sim_b}, n = {n_b}) scores {sim_b * min(n_b / beta, 1):.3f}, so B wins "
        f"here; but if B's similarity were only 0.25, A would score "
        f"{sim_a * min(n_a / beta, 1):.3f} against "
        f"{0.25 * min(n_b / beta, 1):.3f}, and A would win. Neither neighbour should be "
        f"chosen by overlap alone."
    )

    lines.append("")
    lines.append("Q1.6 - DOES MORE CO-RATED ITEMS NECESSARILY INCREASE COSINE?")
    lines.append(
        f"No. A=[5, 1], B=[5, 1] has cosine {cosine_of([5, 1], [5, 1]):.3f}. Adding a third "
        f"co-rated item with A=5 and B=1 gives A=[5, 1, 5], B=[5, 1, 1] and cosine "
        f"{cosine_of([5, 1, 5], [5, 1, 1]):.3f}: the overlap grew from 2 to 3 and the "
        f"similarity fell. The same happens in the data: mean raw cosine is "
        f"{bins.loc['1', 'MeanRawCosine']:.3f} at 1 co-rated item and "
        f"{bins.loc['50+', 'MeanRawCosine']:.3f} at 50 or more."
    )

    lines.append("")
    lines.append("FIVE DOCUMENTED COUNTEREXAMPLES (see five_counterexamples.csv)")
    for _, row in counterexamples.iterrows():
        if pd.isna(row["TargetUser"]):
            who = "synthetic case"
        else:
            who = f"target {int(row['TargetUser'])} / neighbour {int(row['NeighborUser'])}"
        jaccard = "n/a" if pd.isna(row["Jaccard"]) else f"{row['Jaccard']:.4f}"
        lines.append(
            f"{row['ID']}: {row['Counterexample']} [{who}; co-rated "
            f"{int(row['CoRatedItems'])}; raw cosine {row['RawCosine']:.4f}; Jaccard {jaccard}]"
        )

    return "\n".join(lines)


def save_additional_results(
    bin_table,
    relationship,
    counterexamples,
    discussion_text
):
    bin_table.to_csv(OUTPUT_DIR / "cosine_by_overlap_bin.csv", index=False)
    relationship.to_csv(OUTPUT_DIR / "cosine_jaccard_relationship.csv", index=False)
    counterexamples.to_csv(OUTPUT_DIR / "five_counterexamples.csv", index=False)

    with open(OUTPUT_DIR / "discussion_questions.txt", "w", encoding="utf-8") as file:
        file.write(discussion_text + "\n")


def print_results(results, examples, bin_table, relationship, discussion_text):
    low, larger, low_jaccard, relative = examples
    print("\nSECTION 1 - PART 2")
    print("=" * 60)
    print("Target users:", results["TargetUser"].nunique())
    print("Eligible target-neighbor pairs:", len(results))
    print("Pairs with zero co-rated items:", int((results["CoRatedItems"] == 0).sum()))
    print("Pairs with defined cosine:", int(results["RawCosine"].notna().sum()))
    print("Average overlap, including zero-overlap pairs:", round(results["CoRatedItems"].mean(), 2))
    print("Average raw cosine, defined pairs only:", round(results["RawCosine"].mean(), 4))
    print("Average Jaccard, all pairs:", round(results["Jaccard"].mean(), 4))
    print("\nRAW COSINE BY NUMBER OF CO-RATED ITEMS:")
    print(bin_table.to_string(index=False))
    print("\nRELATIONSHIP BETWEEN COSINE, JACCARD AND OVERLAP:")
    print(relationship.to_string(index=False))

    for title, frame in [
        ("Five low-overlap pairs with high cosine", low),
        ("Five pairs with larger overlap", larger),
        ("Five pairs with high cosine and low Jaccard", low_jaccard),
        ("High agreement but low overlap relative to histories", relative)
    ]:
        print(f"\n{title}:")
        if frame.empty:
            print("No pairs met the selected thresholds.")
        else:
            print(frame.head(5).to_string(index=False))

    print("\nINTERPRETATION AND ANALYTICAL QUESTIONS\n")
    print(discussion_text)

    print("\nSaved results to:", OUTPUT_DIR)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ratings, target_users = load_data()
    results = calculate_target_pairs(ratings, target_users)
    examples = select_pair_examples(results, ratings)
    bin_table = summarize_cosine_by_overlap(results)
    relationship = analyze_cosine_jaccard_relationship(results)
    counterexamples = build_counterexamples(results, examples)
    discussion_text = build_discussion(
        results, examples, bin_table, relationship, counterexamples
    )
    save_results(results, examples)
    save_additional_results(
        bin_table, relationship, counterexamples, discussion_text
    )
    create_scatter_plot(results)
    print_results(
        results, examples, bin_table, relationship, discussion_text
    )


if __name__ == "__main__":
    main()