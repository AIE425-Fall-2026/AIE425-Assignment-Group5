# AIE425 Assignment Group 5 | Ali Osama (223105550), Jana Mohamed (223103134), Farah Abdelaziz (223102501)
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_FILE = PROJECT_ROOT / "dataset" / "ml-1m" / "ratings.dat"
RESULTS_DIR = PROJECT_ROOT / "results"
SHARED_DIR = RESULTS_DIR / "shared"
TARGET_FILE = SHARED_DIR / "target_users.csv"

RANDOM_SEED = 425
TEST_RATIO = 0.20
VALIDATION_RATIO = 0.20
NUMBER_OF_TARGET_USERS = 30


def load_ratings():
    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {DATASET_FILE}"
        )

    ratings = pd.read_csv(
        DATASET_FILE,
        sep="::",
        engine="python",
        names=["UserID", "MovieID", "Rating", "Timestamp"]
    )

    ratings = ratings.dropna().copy()

    ratings["UserID"] = pd.to_numeric(
        ratings["UserID"], errors="coerce"
    )

    ratings["MovieID"] = pd.to_numeric(
        ratings["MovieID"], errors="coerce"
    )

    ratings["Rating"] = pd.to_numeric(
        ratings["Rating"], errors="coerce"
    )

    ratings["Timestamp"] = pd.to_numeric(
        ratings["Timestamp"], errors="coerce"
    )

    ratings = ratings.dropna().copy()

    ratings = ratings[
        (ratings["UserID"] > 0) &
        (ratings["MovieID"] > 0) &
        (ratings["Rating"].between(1, 5))
    ].copy()

    ratings["UserID"] = ratings["UserID"].astype(int)
    ratings["MovieID"] = ratings["MovieID"].astype(int)

    duplicate_count = ratings.duplicated(
        ["UserID", "MovieID"],
        keep=False
    ).sum()

    ratings = ratings.sort_values(
        ["Timestamp", "UserID", "MovieID"],
        kind="stable"
    ).drop_duplicates(
        ["UserID", "MovieID"],
        keep="last"
    )

    ratings = ratings.reset_index(drop=True)

    print("Dataset loaded successfully.")
    print("Duplicate records found:", duplicate_count)
    print("Valid ratings:", len(ratings))

    return ratings


def create_holdout(data, ratio, random_state):
    rng = np.random.default_rng(random_state)

    user_remaining = data["UserID"].value_counts().to_dict()
    movie_remaining = data["MovieID"].value_counts().to_dict()

    target_size = round(len(data) * ratio)

    shuffled_positions = rng.permutation(len(data))

    selected_positions = []

    for position in shuffled_positions:
        if len(selected_positions) == target_size:
            break

        row = data.iloc[position]

        user_id = row["UserID"]
        movie_id = row["MovieID"]

        if user_remaining[user_id] <= 1:
            continue

        if movie_remaining[movie_id] <= 1:
            continue

        selected_positions.append(position)

        user_remaining[user_id] -= 1
        movie_remaining[movie_id] -= 1

    if len(selected_positions) != target_size:
        raise ValueError(
            "The requested holdout size could not be reached "
            "while keeping every user and movie represented "
            "in the remaining data."
        )

    selected_mask = np.zeros(len(data), dtype=bool)
    selected_mask[selected_positions] = True

    holdout = data.loc[selected_mask].copy()
    remaining = data.loc[~selected_mask].copy()

    return (
        remaining.reset_index(drop=True),
        holdout.reset_index(drop=True)
    )


def select_target_users(train_data, test_data, random_state):
    train_counts = train_data["UserID"].value_counts()
    test_counts = test_data["UserID"].value_counts()

    user_activity = pd.DataFrame({
        "TrainCount": train_counts,
        "TestCount": test_counts
    }).fillna(0)

    eligible = user_activity[
        (user_activity["TrainCount"] >= 20) &
        (user_activity["TestCount"] >= 10)
    ].copy()

    if len(eligible) < NUMBER_OF_TARGET_USERS:
        raise ValueError(
            f"Only {len(eligible)} eligible users were found. "
            "At least 30 are required."
        )

    # Many users have the same TrainCount, so ties must be broken by an
    # explicit rule (UserID). Without it, the order of tied users can
    # differ between machines/library versions and change the selection.
    eligible = eligible.rename_axis("UserID").reset_index()
    eligible = eligible.sort_values(
        ["TrainCount", "UserID"],
        kind="stable"
    ).set_index("UserID")

    eligible["ActivityTier"] = pd.qcut(
        eligible["TrainCount"].rank(method="first"),
        q=3,
        labels=["Low", "Medium", "High"]
    )

    rng = np.random.default_rng(random_state)

    selected_users = []

    for tier in ["Low", "Medium", "High"]:
        tier_users = eligible[
            eligible["ActivityTier"] == tier
        ]

        if len(tier_users) < 10:
            raise ValueError(
                f"Not enough eligible users in the {tier} "
                "activity group."
            )

        chosen = rng.choice(
            tier_users.index.to_numpy(),
            size=10,
            replace=False
        )

        selected_users.extend(chosen)

    targets = eligible.loc[selected_users].reset_index()

    targets = targets.rename(
        columns={"index": "UserID"}
    )

    targets = targets[
        ["UserID", "ActivityTier", "TrainCount", "TestCount"]
    ]

    return targets


def load_frozen_targets(train_data, test_data):
    """Reuse the saved target users if the file exists (keeps every
    downstream result consistent). The saved list is re-checked against
    the assignment rules. Returns None when no saved list exists."""
    if not TARGET_FILE.exists():
        return None

    saved = pd.read_csv(TARGET_FILE)

    train_counts = train_data["UserID"].value_counts()
    test_counts = test_data["UserID"].value_counts()

    ids = saved["UserID"]

    if len(saved) != NUMBER_OF_TARGET_USERS or ids.nunique() != len(ids):
        raise ValueError("Saved target_users.csv must hold 30 unique users.")

    if not ids.isin(train_counts.index).all():
        raise ValueError("A saved target user has no training ratings.")

    if (train_counts.reindex(ids).values < 20).any():
        raise ValueError("A saved target user has fewer than 20 training ratings.")

    if (test_counts.reindex(ids).fillna(0).values < 10).any():
        raise ValueError("A saved target user has fewer than 10 test ratings.")

    if not (saved["ActivityTier"].value_counts() == 10).all():
        raise ValueError("Saved targets must contain 10 Low, 10 Medium, 10 High.")

    if (saved["TrainCount"].values != train_counts.reindex(ids).values).any():
        raise ValueError("Saved TrainCount does not match the current training split.")

    print("Using saved target users from", TARGET_FILE.name,
          "(validated against the assignment rules).")

    return saved


def save_results(train_data, validation_data, test_data, targets):
    SHARED_DIR.mkdir(parents=True, exist_ok=True)

    train_data.to_csv(
        SHARED_DIR / "train_ratings.csv",
        index=False
    )

    validation_data.to_csv(
        SHARED_DIR / "validation_ratings.csv",
        index=False
    )

    test_data.to_csv(
        SHARED_DIR / "test_ratings.csv",
        index=False
    )

    targets.to_csv(
        SHARED_DIR / "target_users.csv",
        index=False
    )

    print("\nAll files were saved successfully.")


def check_results(train_data, validation_data, test_data, targets):
    train_users = set(train_data["UserID"])
    train_movies = set(train_data["MovieID"])

    test_users = set(test_data["UserID"])
    test_movies = set(test_data["MovieID"])

    assert test_users.issubset(train_users)
    assert test_movies.issubset(train_movies)

    assert len(targets) == NUMBER_OF_TARGET_USERS

    print("\nDATA SPLIT SUMMARY")
    print("=" * 40)

    print("Training ratings:", len(train_data))
    print("Validation ratings:", len(validation_data))
    print("Test ratings:", len(test_data))

    print("\nTarget user distribution:")
    print(targets["ActivityTier"].value_counts())

    print("\nTarget user details:")
    print(targets.to_string(index=False))

    print("\nEvery test user is represented in training.")
    print("Every test movie is represented in training.")
    print("All target users meet the required rating counts.")


def main():
    ratings = load_ratings()

    training_pool, test_data = create_holdout(
        ratings,
        TEST_RATIO,
        RANDOM_SEED
    )

    train_data, validation_data = create_holdout(
        training_pool,
        VALIDATION_RATIO,
        RANDOM_SEED + 1
    )

    targets = load_frozen_targets(train_data, test_data)

    if targets is None:
        targets = select_target_users(
            train_data,
            test_data,
            RANDOM_SEED
        )

    save_results(
        train_data,
        validation_data,
        test_data,
        targets
    )

    check_results(
        train_data,
        validation_data,
        test_data,
        targets
    )

    print("\nRandom seed:", RANDOM_SEED)
    print("Test ratio:", TEST_RATIO)
    print("Validation ratio:", VALIDATION_RATIO)


if __name__ == "__main__":
    main()