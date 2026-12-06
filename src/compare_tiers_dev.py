
"""
Compare Tier 1, Tier 2, and Tier 3 on identical retained matches.

Inputs:
  1. Original selected matches CSV
  2. tier2_match_features.csv
  3. tier3_match_features.csv

The Tier 2 and Tier 3 feature CSVs must already exist.
This script evaluates development data only. It does NOT evaluate test data.
"""

import json
import os
import sys
import tempfile

import pandas as pd

import baseline
import tier2 as t2


# ------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------

M_GRID = [5, 10, 20]

TIER1_FEATURES = baseline.FEATURES

# Match the Tier 2 configuration in tier2.py:
# baseline features + VADER features + document volume.
TIER2_FEATURES = (
    baseline.FEATURES
    + t2.SENT_FEATURES
    + ["LogDocs"]
)

# These names match the Tier 3 output CSV.
TIER3_FEATURES = baseline.FEATURES + [
    "NLI_H",
    "NLI_D",
    "NLI_A",
    "NLI_pN",
    "LogComments",
]


# ------------------------------------------------------------
# LOAD AND COMBINE FEATURES
# ------------------------------------------------------------

def load_comparison_data(matches_csv, tier2_csv, tier3_csv):

    # Load original match data using the existing Tier 2 loader.
    matches = t2.load_matches(matches_csv)

    # Load saved Tier 2 features
    print("\nReading Tier 2 file:", os.path.abspath(tier2_csv))

    tier2_data = pd.read_csv(tier2_csv)
    tier2_data.columns = tier2_data.columns.str.strip()

    print("Tier 2 columns:", tier2_data.columns.tolist())

    required_tier2 = [
        "match_id",
        "SentHome",
        "SentAway",
        "SentDiff",
        "SentAll",
        "n_docs",
        "LogDocs",
    ]

    missing = [
        c for c in required_tier2
        if c not in tier2_data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing Tier 2 columns: {missing}\n"
            f"Actual columns: {tier2_data.columns.tolist()}"
        )

    tier2_data = tier2_data[required_tier2].copy()


    # Load saved Tier 3 features
    print("\nReading Tier 3 file:", os.path.abspath(tier3_csv))

    tier3_data = pd.read_csv(tier3_csv)
    tier3_data.columns = tier3_data.columns.str.strip()

    print("Tier 3 columns:", tier3_data.columns.tolist())

    required_tier3 = [
        "match_id",
        "n_comments",
        "NLI_H",
        "NLI_D",
        "NLI_A",
        "NLI_pN",
        "LogComments",
    ]

    missing = [
        c for c in required_tier3
        if c not in tier3_data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing Tier 3 columns: {missing}\n"
            f"Actual columns: {tier3_data.columns.tolist()}"
        )

    tier3_data = tier3_data[required_tier3].copy()

    tier3_data["LogComments"] = (
        __import__("numpy").log1p(tier3_data["n_comments"])
    )

    # Check for duplicate match IDs before merging.
    if tier2_data["match_id"].duplicated().any():
        raise ValueError("Duplicate match IDs in Tier 2 features.")

    if tier3_data["match_id"].duplicated().any():
        raise ValueError("Duplicate match IDs in Tier 3 features.")

    # Merge all features onto the original match table.
    data = matches.merge(
        tier2_data.drop(columns=["n_docs"]),
        on="match_id",
        how="left",
        validate="one_to_one",
    )

    data = data.merge(
        tier3_data,
        on="match_id",
        how="left",
        validate="one_to_one",
    )

    # Use baseline.load() to preserve the original sorting,
    # feature construction, and preprocessing behavior.
    with tempfile.NamedTemporaryFile(
        suffix=".csv",
        delete=False
    ) as temp:
        temp_path = temp.name

    try:
        data.to_csv(temp_path, index=False)
        data = baseline.load(temp_path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    return data


# ------------------------------------------------------------
# EVALUATE ALL THREE TIERS
# ------------------------------------------------------------

def evaluate_all_tiers(data, outdir):

    os.makedirs(outdir, exist_ok=True)

    # Establish the chronological split BEFORE filtering matches.
    b1 = baseline.snap(data, 260)
    b2 = baseline.snap(data, 320)

    print(f"Original training matches: {b1}")
    print(f"Original development matches: {b2 - b1}")
    print(f"Test matches reserved: {len(data) - b2}")

    # Only train and development are used here.
    trainval = data.iloc[:b2].copy()

    # Verify that Tier 3 comment counts exist for all train/dev matches.
    if trainval["n_comments"].isna().any():
        missing_count = int(trainval["n_comments"].isna().sum())
        raise ValueError(
            f"{missing_count} training/development matches are missing "
            "Tier 3 comment counts. Check tier3_match_features.csv."
        )

    trainval["n_comments"] = trainval["n_comments"].astype(int)

    # Preserve original split membership.
    train_indices = set(data.index[:b1])
    dev_indices = set(data.index[b1:b2])

    results = []
    predictions = []

    for m in M_GRID:

        print(f"\nEvaluating minimum comment threshold m={m}")

        # Apply the same threshold to every tier.
        kept = trainval[trainval["n_comments"] >= m].copy()

        train = kept[kept.index.isin(train_indices)].copy()
        dev = kept[kept.index.isin(dev_indices)].copy()

        print(f"  Training matches: {len(train)}")
        print(f"  Development matches: {len(dev)}")

        if train.empty or dev.empty:
            raise ValueError(f"No training or development matches for m={m}.")

        # Check that the three models have exactly the same match IDs.
        train_ids = set(train["match_id"])
        dev_ids = set(dev["match_id"])

        conditions = {
            "Tier 1": TIER1_FEATURES,
            "Tier 2": TIER2_FEATURES,
            "Tier 3": TIER3_FEATURES,
        }

        # Verify required features exist.
        for name, features in conditions.items():
            missing = [
                c for c in features
                if c not in train.columns or c not in dev.columns
            ]

            if missing:
                raise ValueError(
                    f"{name} is missing feature columns: {missing}"
                )

        # Verify that the retained Tier 3 features are available.
        nli_columns = [
            "NLI_H", "NLI_D", "NLI_A", "NLI_pN", "LogComments"
        ]

        if train[nli_columns].isna().any().any():
            raise ValueError(
                f"Missing Tier 3 features in training data for m={m}."
            )

        if dev[nli_columns].isna().any().any():
            raise ValueError(
                f"Missing Tier 3 features in development data for m={m}."
            )

        for model_name, features in conditions.items():

            metrics, probabilities, classes, y_pred = t2.fit_eval(
                train,
                dev,
                features,
            )

            results.append({
                "m": m,
                "model": model_name,
                "n_train": len(train),
                "n_dev": len(dev),
                "accuracy": metrics["dev_accuracy"],
                "macro_f1": metrics["dev_macro_f1"],
                "log_loss": metrics["dev_log_loss"],
                "recall_H": metrics["dev_recall"]["H"],
                "recall_D": metrics["dev_recall"]["D"],
                "recall_A": metrics["dev_recall"]["A"],
            })

            # Save predictions so you can inspect individual matches.
            output = dev[
                ["match_id", "MatchDate", "HomeTeam", "AwayTeam"]
            ].copy()

            output["m"] = m
            output["model"] = model_name
            output["actual"] = dev["FTResult"].values
            output["predicted"] = y_pred

            for i, class_name in enumerate(classes):
                output[f"P_{class_name}"] = probabilities[:, i]

            predictions.append(output)

            print(
                f"  {model_name}: "
                f"Accuracy={metrics['dev_accuracy']:.4f}, "
                f"Macro-F1={metrics['dev_macro_f1']:.4f}, "
                f"Log loss={metrics['dev_log_loss']:.4f}"
            )

        # Save the exact retained match IDs for reproducibility.
        ids_output = pd.concat([
            pd.DataFrame({
                "m": m,
                "split": "train",
                "match_id": train["match_id"].values,
            }),
            pd.DataFrame({
                "m": m,
                "split": "dev",
                "match_id": dev["match_id"].values,
            }),
        ], ignore_index=True)

        ids_path = os.path.join(
            outdir, f"retained_match_ids_m{m}.csv"
        )
        ids_output.to_csv(ids_path, index=False)

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        os.path.join(outdir, "tier_comparison_results.csv"),
        index=False,
    )

    predictions_df = pd.concat(
        predictions,
        ignore_index=True,
    )

    predictions_df.to_csv(
        os.path.join(outdir, "tier_comparison_predictions.csv"),
        index=False,
    )

    with open(
        os.path.join(outdir, "tier_comparison_results.json"),
        "w",
    ) as f:
        json.dump(results, f, indent=2)

    print("\n========== FINAL DEVELOPMENT COMPARISON ==========")
    print(
        results_df[
            ["m", "model", "n_train", "n_dev",
             "accuracy", "macro_f1", "log_loss"]
        ].to_string(index=False)
    )

    print(f"\nResults saved in: {outdir}")


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

if __name__ == "__main__":

    if len(sys.argv) < 4:
        raise SystemExit(
            "Usage:\n"
            "python src/compare_tiers.py "
            "matches.csv tier2_match_features.csv "
            "tier3_match_features.csv [output_folder]"
        )

    matches_csv = sys.argv[1]
    tier2_csv = sys.argv[2]
    tier3_csv = sys.argv[3]

    outdir = (
        sys.argv[4]
        if len(sys.argv) > 4
        else "results/comparison"
    )

    data = load_comparison_data(
        matches_csv,
        tier2_csv,
        tier3_csv,
    )

    evaluate_all_tiers(data, outdir)

# python src/compare_tiers_dev.py data/reddit_comments_match_data.csv results/tier2_match_features.csv results/tier3_match_features.csv results/comparison