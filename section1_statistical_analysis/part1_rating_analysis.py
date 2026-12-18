"""
AIE425 Intelligent Recommender Systems - Assignment 1
Section 1, Part 1: Rating Distribution and User Behavior
Student: Ali Osama | Student ID: 223105550
"""
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


STUDENT_NAME = "Ali Osama"
STUDENT_ID = "223105550"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHARED_DIR = PROJECT_ROOT / "results" / "shared"
DATA_FILE = SHARED_DIR / "train_ratings.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "section1_part1"

RATING_SCALE = [1, 2, 3, 4, 5]
STRICT_LIMIT = 3.0
GENEROUS_LIMIT = 4.0


def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "Training data not found. Run utils/prepare_dataset.py first."
        )

    ratings = pd.read_csv(DATA_FILE)

    required_columns = {"UserID", "MovieID", "Rating"}

    if not required_columns.issubset(ratings.columns):
        raise ValueError(
            "The dataset must contain UserID, MovieID and Rating."
        )

    ratings = ratings.dropna(
        subset=["UserID", "MovieID", "Rating"]
    ).copy()

    ratings["UserID"] = ratings["UserID"].astype(int)
    ratings["MovieID"] = ratings["MovieID"].astype(int)
    ratings["Rating"] = ratings["Rating"].astype(float)

    if ratings.duplicated(["UserID", "MovieID"]).any():
        raise ValueError("Duplicate user-movie ratings were found.")

    if not ratings["Rating"].between(1, 5).all():
        raise ValueError("Ratings must be between 1 and 5.")

    return ratings


def calculate_statistics(ratings):
    user_stats = ratings.groupby("UserID").agg(
        RatingCount=("Rating", "count"),
        AverageRating=("Rating", "mean"),
        RatingStd=("Rating", "std")
    ).reset_index()

    item_stats = ratings.groupby("MovieID").agg(
        RatingCount=("Rating", "count"),
        AverageRating=("Rating", "mean")
    ).reset_index()

    rating_distribution = (
        ratings["Rating"]
        .value_counts()
        .reindex(RATING_SCALE, fill_value=0)
        .sort_index()
        .rename_axis("Rating")
        .reset_index(name="Count")
    )

    rating_distribution["Percentage"] = (
        rating_distribution["Count"] / len(ratings) * 100
    )

    return user_stats, item_stats, rating_distribution


def calculate_matrix_density(ratings):
    number_of_users = ratings["UserID"].nunique()
    number_of_items = ratings["MovieID"].nunique()
    observed_ratings = len(ratings)

    total_possible_ratings = number_of_users * number_of_items

    density = (
        observed_ratings / total_possible_ratings
    ) * 100

    sparsity = 100 - density

    return {
        "Users": number_of_users,
        "Items": number_of_items,
        "ObservedRatings": observed_ratings,
        "PossibleRatings": total_possible_ratings,
        "Density": density,
        "Sparsity": sparsity
    }


def classify_rating_distribution(distribution):
    counts = distribution.sort_values("Rating")["Count"].to_numpy(dtype=float)

    if counts.sum() == 0:
        return "Undefined"

    peak_rating = int(
        distribution.loc[distribution["Count"].idxmax(), "Rating"]
    )
    interior_mean = float(np.mean(counts[1:-1]))

    if counts[0] > interior_mean and counts[-1] > interior_mean:
        return "U-shaped"

    if counts[0] > 1.25 * interior_mean and counts[0] > counts[-1]:
        return "Reverse J-shaped"

    if counts[-1] > 1.25 * interior_mean and counts[-1] > counts[0]:
        return "J-shaped"

    return f"Other distribution (highest frequency at rating {peak_rating})"


def calculate_top_items(item_stats):
    number_of_items = len(item_stats)

    top_count = max(
        1,
        int(np.ceil(number_of_items * 0.10))
    )

    top_items = item_stats.sort_values(
        "RatingCount",
        ascending=False
    ).head(top_count).copy()

    total_ratings = item_stats["RatingCount"].sum()

    top_share = (
        top_items["RatingCount"].sum() / total_ratings
    ) * 100

    return top_items, top_share, top_count


def categorize_users(user_stats):
    conditions = [
        user_stats["AverageRating"] < STRICT_LIMIT,
        user_stats["AverageRating"].between(
            STRICT_LIMIT, GENEROUS_LIMIT, inclusive="both"
        ),
        user_stats["AverageRating"] > GENEROUS_LIMIT
    ]

    categories = [
        "Strict",
        "Moderate",
        "Generous"
    ]

    user_stats = user_stats.copy()

    user_stats["RaterCategory"] = np.select(
        conditions,
        categories,
        default="Unknown"
    )

    category_summary = user_stats.groupby(
        "RaterCategory"
    ).agg(
        NumberOfUsers=("UserID", "count"),
        AverageActivity=("RatingCount", "mean"),
        AverageRating=("AverageRating", "mean")
    ).reset_index()

    category_summary["UserPercentage"] = (
        category_summary["NumberOfUsers"] /
        len(user_stats) * 100
    )

    return user_stats, category_summary


def find_similar_average_users(user_stats, ratings):
    user_histories = {
        user_id: set(group["MovieID"])
        for user_id, group in ratings.groupby("UserID")
    }

    user_groups = user_stats.copy()

    user_groups["RoundedAverage"] = (
        user_groups["AverageRating"].round(2)
    )

    best_group = None
    best_score = float("inf")

    for _, group in user_groups.groupby("RoundedAverage"):

        if len(group) < 3:
            continue

        candidate_users = group["UserID"].tolist()

        seed_user = group.sort_values(
            "RatingCount",
            ascending=False
        ).iloc[0]["UserID"]

        selected_users = [seed_user]

        remaining_users = [
            user for user in candidate_users
            if user != seed_user
        ]

        while len(selected_users) < 3:

            best_user = None
            lowest_similarity = float("inf")

            for candidate in remaining_users:

                similarities = []

                for selected in selected_users:

                    intersection = len(
                        user_histories[candidate].intersection(
                            user_histories[selected]
                        )
                    )

                    union = len(
                        user_histories[candidate].union(
                            user_histories[selected]
                        )
                    )

                    similarities.append(
                        intersection / union if union else 0
                    )

                average_similarity = np.mean(similarities)

                if average_similarity < lowest_similarity:
                    lowest_similarity = average_similarity
                    best_user = candidate

            selected_users.append(best_user)
            remaining_users.remove(best_user)

        pair_scores = []

        for user_a, user_b in combinations(selected_users, 2):

            intersection = len(
                user_histories[user_a].intersection(
                    user_histories[user_b]
                )
            )

            union = len(
                user_histories[user_a].union(
                    user_histories[user_b]
                )
            )

            pair_scores.append(
                intersection / union if union else 0
            )

        group_score = np.mean(pair_scores)

        if group_score < best_score:
            best_score = group_score
            best_group = selected_users

    if best_group is None:
        raise ValueError(
            "Could not find three users with similar average ratings."
        )

    selected_stats = user_stats[
        user_stats["UserID"].isin(best_group)
    ].copy()

    selected_stats.to_csv(
        OUTPUT_DIR / "similar_average_users.csv",
        index=False
    )

    pair_results = []

    for user_a, user_b in combinations(best_group, 2):

        history_a = user_histories[user_a]
        history_b = user_histories[user_b]

        intersection = len(history_a.intersection(history_b))
        union = len(history_a.union(history_b))

        jaccard = intersection / union if union else 0

        pair_results.append({
            "UserA": user_a,
            "UserB": user_b,
            "CommonMovies": intersection,
            "TotalUniqueMovies": union,
            "JaccardSimilarity": jaccard
        })

    pair_results = pd.DataFrame(pair_results)

    pair_results.to_csv(
        OUTPUT_DIR / "similar_average_user_comparison.csv",
        index=False
    )

    return selected_stats, pair_results


def describe_strength(value):
    size = abs(value)

    if size < 0.10:
        return "negligible"
    if size < 0.30:
        return "weak"
    if size < 0.50:
        return "moderate"
    return "strong"


def analyze_activity_vs_average(user_stats):
    """Task 7: numerical evidence for activity versus average rating."""
    counts = user_stats["RatingCount"]
    averages = user_stats["AverageRating"]

    pearson_r, pearson_p = stats.pearsonr(counts, averages)
    spearman_rho, spearman_p = stats.spearmanr(counts, averages)
    log_r, log_p = stats.pearsonr(np.log1p(counts), averages)

    correlation_table = pd.DataFrame({
        "Measure": [
            "Pearson r (count vs average)",
            "Spearman rho (count vs average)",
            "Pearson r (log(1+count) vs average)"
        ],
        "Value": [pearson_r, spearman_rho, log_r],
        "PValue": [pearson_p, spearman_p, log_p]
    })

    quartiles = pd.qcut(
        counts.rank(method="first"),
        q=4,
        labels=["Q1 (least active)", "Q2", "Q3", "Q4 (most active)"]
    )

    quartile_summary = user_stats.assign(
        ActivityQuartile=quartiles
    ).groupby(
        "ActivityQuartile",
        observed=True
    ).agg(
        NumberOfUsers=("UserID", "count"),
        MinRatings=("RatingCount", "min"),
        MaxRatings=("RatingCount", "max"),
        MeanAverageRating=("AverageRating", "mean"),
        MedianAverageRating=("AverageRating", "median")
    ).reset_index()

    return correlation_table, quartile_summary


def calculate_full_dataset_profile(training_ratings):
    """Profile of the full cleaned dataset next to the training split."""
    split_files = [
        "train_ratings.csv",
        "validation_ratings.csv",
        "test_ratings.csv"
    ]

    full_ratings = pd.concat(
        [pd.read_csv(SHARED_DIR / name) for name in split_files],
        ignore_index=True
    )

    datasets = [
        ("Full cleaned dataset (train + validation + test)", full_ratings),
        ("Training split (used for the Section 1 Part 1 tables)",
         training_ratings)
    ]

    rows = []

    for label, data in datasets:
        row = {"Dataset": label}
        row.update(calculate_matrix_density(data))

        shares = data["Rating"].value_counts(
            normalize=True
        ).reindex(RATING_SCALE, fill_value=0) * 100

        for rating in RATING_SCALE:
            row[f"Percent_Rating_{rating}"] = shares[rating]

        rows.append(row)

    return pd.DataFrame(rows)


def sample_pair_correlations(
    ratings,
    number_of_pairs=2000,
    minimum_common=20,
    seed=425
):
    """Pearson correlation on co-rated items for random user pairs.
    Only common ratings are used; missing ratings are never zeros."""
    histories = {}

    for user_id, group in ratings.groupby("UserID"):
        ordered = group.sort_values("MovieID")
        histories[user_id] = (
            ordered["MovieID"].to_numpy(),
            ordered["Rating"].to_numpy()
        )

    user_ids = np.array(sorted(histories))
    rng = np.random.default_rng(seed)

    correlations = []
    attempts = 0

    while (len(correlations) < number_of_pairs
           and attempts < 200 * number_of_pairs):
        attempts += 1

        user_a, user_b = rng.choice(user_ids, size=2, replace=False)

        movies_a, ratings_a = histories[user_a]
        movies_b, ratings_b = histories[user_b]

        common, index_a, index_b = np.intersect1d(
            movies_a, movies_b,
            assume_unique=True,
            return_indices=True
        )

        if len(common) < minimum_common:
            continue

        values_a = ratings_a[index_a]
        values_b = ratings_b[index_b]

        if values_a.std() == 0 or values_b.std() == 0:
            continue

        correlations.append(np.corrcoef(values_a, values_b)[0, 1])

    return np.array(correlations)


def build_discussion(
    distribution_shape,
    rating_distribution,
    user_stats,
    item_stats,
    category_summary,
    selected_users,
    pair_results,
    correlation_table,
    quartile_summary,
    pair_correlations
):
    """Numerical interpretation for Task 7, Task 8 and Q1.1 - Q1.3.
    Every number in the text is computed here, none is typed by hand."""
    peak_row = rating_distribution.loc[
        rating_distribution["Count"].idxmax()
    ]
    peak_rating = int(peak_row["Rating"])
    peak_percentage = peak_row["Percentage"]

    high_percentage = rating_distribution.loc[
        rating_distribution["Rating"] >= 4, "Percentage"
    ].sum()

    one_star_percentage = rating_distribution.loc[
        rating_distribution["Rating"] == 1, "Percentage"
    ].iloc[0]

    category_share = category_summary.set_index(
        "RaterCategory"
    )["UserPercentage"]

    if distribution_shape == "J-shaped":
        shape_note = "This dataset is J-shaped."
    else:
        shape_note = (
            "This dataset is not J-shaped, but the same reasoning applies."
        )

    pearson_r, spearman_rho, log_r = correlation_table["Value"].to_numpy()
    first_quartile_mean = quartile_summary["MeanAverageRating"].iloc[0]
    last_quartile_mean = quartile_summary["MeanAverageRating"].iloc[-1]
    direction = "lower" if spearman_rho < 0 else "higher"

    lines = []

    lines.append("TASK 7 - DO MORE ACTIVE USERS RATE HIGHER OR LOWER?")
    lines.append(
        f"Spearman rho = {spearman_rho:.3f} ({describe_strength(spearman_rho)}), "
        f"Pearson r = {pearson_r:.3f}, Pearson r with log(1+count) = "
        f"{log_r:.3f}. The mean user average is {first_quartile_mean:.3f} "
        f"in the least active quarter and {last_quartile_mean:.3f} in the "
        f"most active quarter. Conclusion: more active users tend to give "
        f"{direction} average ratings, but the relationship is "
        f"{describe_strength(spearman_rho)}: activity explains only about "
        f"{100 * log_r ** 2:.1f}% of the variance of user averages."
    )

    lines.append("")
    lines.append("TASK 8 - THREE USERS WITH NEARLY IDENTICAL AVERAGES")
    ids = selected_users["UserID"].tolist()
    averages = selected_users["AverageRating"]
    lines.append(
        f"Users {ids} have average ratings "
        f"{[round(v, 4) for v in averages]} (largest difference "
        f"{averages.max() - averages.min():.4f}). They rated "
        f"{selected_users['RatingCount'].tolist()} movies, with rating "
        f"standard deviations {[round(v, 3) for v in selected_users['RatingStd']]}. "
        f"The largest pairwise Jaccard similarity of their rated-movie sets "
        f"is {pair_results['JaccardSimilarity'].max():.3f} (common movies per "
        f"pair: {pair_results['CommonMovies'].tolist()}). The average only "
        f"summarises the level of a user's ratings; it says nothing about "
        f"WHICH movies were rated or how the user's ratings vary, so users "
        f"with the same average can have completely different histories."
    )

    lines.append("")
    lines.append("Q1.1 - DOES A STRONG J-SHAPED DISTRIBUTION MEAN SIMILAR PREFERENCES?")
    lines.append(
        f"No. A J-shaped distribution only describes the pooled counts of "
        f"rating values; it does not say which items each user liked. "
        f"{shape_note} Rating {peak_rating} is the most frequent "
        f"({peak_percentage:.2f}%), {high_percentage:.2f}% of ratings are 4 "
        f"or 5 and only {one_star_percentage:.2f}% are 1. Even so, users "
        f"differ: user averages range from {user_stats['AverageRating'].min():.2f} "
        f"to {user_stats['AverageRating'].max():.2f} (std "
        f"{user_stats['AverageRating'].std():.2f}); "
        f"{category_share['Strict']:.2f}% of users are Strict and "
        f"{category_share['Generous']:.2f}% are Generous. For "
        f"{len(pair_correlations)} random user pairs with at least 20 "
        f"co-rated movies (seed 425), the Pearson correlation on the common "
        f"movies has mean {pair_correlations.mean():.2f} and std "
        f"{pair_correlations.std():.2f}; it is negative for "
        f"{100 * (pair_correlations < 0).mean():.1f}% of the pairs and above "
        f"0.5 for only {100 * (pair_correlations > 0.5).mean():.1f}%. "
        f"A skewed global distribution therefore coexists with very "
        f"different individual preferences."
    )

    option_a = np.array([5, 1, 5, 1], dtype=float)
    option_b = np.array([1, 5, 1, 5], dtype=float)
    raw_cosine = option_a @ option_b / (
        np.linalg.norm(option_a) * np.linalg.norm(option_b)
    )
    centered_a = option_a - option_a.mean()
    centered_b = option_b - option_b.mean()
    centered_cosine = centered_a @ centered_b / (
        np.linalg.norm(centered_a) * np.linalg.norm(centered_b)
    )

    lines.append("")
    lines.append("Q1.2 - IDENTICAL AVERAGES BUT OPPOSITE PREFERENCES?")
    lines.append(
        f"Yes. On the same four items, User A rates {option_a.astype(int).tolist()} "
        f"and User B rates {option_b.astype(int).tolist()}. Both averages are "
        f"{option_a.mean():.2f}, but they disagree by 4 points on every item. "
        f"Raw cosine similarity is {raw_cosine:.2f} (positive, so a raw-cosine "
        f"recommender would treat them as moderately similar), while "
        f"mean-centered cosine and Pearson correlation are {centered_cosine:.2f} "
        f"(perfectly opposite). Implication for collaborative filtering: equal "
        f"averages are not evidence of shared taste. Similarity must compare "
        f"ratings item by item on common items, and raw cosine can rank "
        f"opposite users as neighbours; the average is useful only as a bias "
        f"to remove (mean-centering)."
    )

    overall_std = ratings_standard_deviation(rating_distribution)
    standard_error_2 = overall_std / np.sqrt(2)
    standard_error_500 = overall_std / np.sqrt(500)
    perfect_items = item_stats[item_stats["AverageRating"] == 5.0]
    popular_items = item_stats[item_stats["RatingCount"] >= 500]

    lines.append("")
    lines.append("Q1.3 - IS 5.0 FROM TWO USERS MORE RELIABLE THAN 4.3 FROM 500?")
    lines.append(
        f"No. With the global rating standard deviation of {overall_std:.2f}, "
        f"the standard error of a mean of 2 ratings is about "
        f"{standard_error_2:.2f}, against {standard_error_500:.2f} for 500 "
        f"ratings (rough estimate: independent ratings, same spread). In the "
        f"training data {len(perfect_items)} items have an average of exactly "
        f"5.0 and {(perfect_items['RatingCount'] <= 2).sum()} of them have at "
        f"most 2 ratings (maximum {perfect_items['RatingCount'].max()}), while "
        f"the highest average among the {len(popular_items)} items with at "
        f"least 500 ratings is {popular_items['AverageRating'].max():.2f}. "
        f"What can be concluded: the 4.3 average is much better estimated. "
        f"What cannot be concluded: that the 5.0 item is actually worse (its "
        f"true mean is simply very uncertain), or that the 4.3 item suits "
        f"every user (an average hides disagreement between raters, and "
        f"people who choose to rate an item may not be representative)."
    )

    return "\n".join(lines)


def ratings_standard_deviation(rating_distribution):
    """Standard deviation of all ratings, from the rating distribution table
    (population formula; counts are the weights)."""
    counts = rating_distribution["Count"].to_numpy(dtype=float)
    values = rating_distribution["Rating"].to_numpy(dtype=float)
    mean = (counts * values).sum() / counts.sum()
    variance = (counts * (values - mean) ** 2).sum() / counts.sum()
    return float(np.sqrt(variance))


def save_additional_results(
    full_profile,
    correlation_table,
    quartile_summary,
    discussion_text
):
    full_profile.to_csv(
        OUTPUT_DIR / "dataset_profile_full_vs_train.csv",
        index=False
    )

    correlation_table.to_csv(
        OUTPUT_DIR / "activity_vs_average_correlations.csv",
        index=False
    )

    quartile_summary.to_csv(
        OUTPUT_DIR / "activity_quartile_summary.csv",
        index=False
    )

    with open(
        OUTPUT_DIR / "discussion_questions.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(discussion_text + "\n")


def create_plots(rating_distribution, user_stats):
    plt.figure(figsize=(9, 5))

    plt.bar(
        rating_distribution["Rating"].astype(str),
        rating_distribution["Count"]
    )

    plt.xlabel("Rating")
    plt.ylabel("Number of Ratings")
    plt.title("Global Rating Distribution")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "rating_distribution.png",
        dpi=300
    )

    plt.close()

    plt.figure(figsize=(9, 5))

    plt.scatter(
        user_stats["RatingCount"],
        user_stats["AverageRating"],
        alpha=0.5
    )

    plt.xscale("log")
    plt.xlabel("Number of Ratings per User (log scale)")
    plt.ylabel("Average Rating")
    plt.title("User Rating Activity versus Average Rating")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "user_activity_vs_average.png",
        dpi=300
    )

    plt.close()


def save_results(
    user_stats,
    item_stats,
    rating_distribution,
    matrix_stats,
    top_items,
    category_summary
):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    user_stats.to_csv(
        OUTPUT_DIR / "user_statistics.csv",
        index=False
    )

    item_stats.to_csv(
        OUTPUT_DIR / "item_statistics.csv",
        index=False
    )

    rating_distribution.to_csv(
        OUTPUT_DIR / "rating_distribution.csv",
        index=False
    )

    top_items.to_csv(
        OUTPUT_DIR / "top_10_percent_items.csv",
        index=False
    )

    category_summary.to_csv(
        OUTPUT_DIR / "user_categories.csv",
        index=False
    )

    pd.DataFrame([matrix_stats]).to_csv(
        OUTPUT_DIR / "matrix_statistics.csv",
        index=False
    )


def print_results(
    ratings,
    user_stats,
    item_stats,
    rating_distribution,
    matrix_stats,
    top_items,
    top_share,
    top_count,
    category_summary,
    selected_users,
    pair_results,
    full_profile,
    correlation_table,
    quartile_summary,
    discussion_text
):
    distribution_shape = classify_rating_distribution(
        rating_distribution
    )

    print("\nSECTION 1 - PART 1")
    print("=" * 55)

    print("\nDATASET SUMMARY")

    print("Number of users:", matrix_stats["Users"])
    print("Number of items:", matrix_stats["Items"])
    print("Observed ratings:", matrix_stats["ObservedRatings"])
    print("Possible ratings:", matrix_stats["PossibleRatings"])

    print("\nMATRIX STATISTICS")

    print(f"Density: {matrix_stats['Density']:.2f}%")
    print(f"Sparsity: {matrix_stats['Sparsity']:.2f}%")

    print("\nGLOBAL RATING DISTRIBUTION")

    print(rating_distribution.to_string(index=False))

    print("\nDistribution shape:", distribution_shape)

    print("\nUSER STATISTICS")

    print("Average ratings per user:",
          round(user_stats["RatingCount"].mean(), 2))

    print("Average user rating:",
          round(user_stats["AverageRating"].mean(), 2))

    print("\nITEM STATISTICS")

    print("Average ratings per item:",
          round(item_stats["RatingCount"].mean(), 2))

    print("Average item rating:",
          round(item_stats["AverageRating"].mean(), 2))

    print("\nTOP 10% MOST FREQUENTLY RATED ITEMS")

    print("Number of selected items:", top_count)
    print("Share of all ratings:", round(top_share, 2), "%")

    print(top_items.head(10).to_string(index=False))

    print("\nUSER RATER CATEGORIES")

    print(category_summary.to_string(index=False))

    print("\nTHREE USERS WITH SIMILAR AVERAGE RATINGS")

    print(selected_users.to_string(index=False))

    print("\nCOMPARISON OF THEIR RATING HISTORIES")

    print(pair_results.to_string(index=False))

    print("\nFULL DATASET PROFILE VERSUS TRAINING SPLIT")

    print(full_profile.to_string(index=False))

    print("\nTASK 7 - ACTIVITY VERSUS AVERAGE RATING")

    print(correlation_table.to_string(index=False))
    print()
    print(quartile_summary.to_string(index=False))

    print("\nINTERPRETATION AND ANALYTICAL QUESTIONS\n")

    print(discussion_text)

    print("\nSaved results in:")
    print(OUTPUT_DIR)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ratings = load_data()

    user_stats, item_stats, rating_distribution = (
        calculate_statistics(ratings)
    )

    matrix_stats = calculate_matrix_density(ratings)

    top_items, top_share, top_count = calculate_top_items(
        item_stats
    )

    user_stats, category_summary = categorize_users(
        user_stats
    )

    selected_users, pair_results = find_similar_average_users(
        user_stats,
        ratings
    )

    correlation_table, quartile_summary = analyze_activity_vs_average(
        user_stats
    )

    full_profile = calculate_full_dataset_profile(ratings)

    pair_correlations = sample_pair_correlations(ratings)

    discussion_text = build_discussion(
        classify_rating_distribution(rating_distribution),
        rating_distribution,
        user_stats,
        item_stats,
        category_summary,
        selected_users,
        pair_results,
        correlation_table,
        quartile_summary,
        pair_correlations
    )

    create_plots(
        rating_distribution,
        user_stats
    )

    save_results(
        user_stats,
        item_stats,
        rating_distribution,
        matrix_stats,
        top_items,
        category_summary
    )

    save_additional_results(
        full_profile,
        correlation_table,
        quartile_summary,
        discussion_text
    )

    print_results(
        ratings,
        user_stats,
        item_stats,
        rating_distribution,
        matrix_stats,
        top_items,
        top_share,
        top_count,
        category_summary,
        selected_users,
        pair_results,
        full_profile,
        correlation_table,
        quartile_summary,
        discussion_text
    )


if __name__ == "__main__":
    main()