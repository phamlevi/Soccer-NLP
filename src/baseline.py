"""Tier 1 baseline: statistics-only multinomial logistic regression.

Usage:  python baseline.py EPL_2025_2026_Selected.csv outputs/

Trains on the chronological training split and scores the DEVELOPMENT split only.
The test split is never evaluated here: it is reserved for one final run after
all design choices are frozen.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, recall_score, log_loss)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

CLASSES = ["H", "D", "A"]         
FEATURES = ["HomeElo", "AwayElo", "Form5Home", "Form5Away", "EloDiff", "Form5Diff"]


# DATA ---------------------------------------------------------------- 
def load(path):
    d = pd.read_csv(path)
    d["MatchDate"] = pd.to_datetime(d["MatchDate"])
    d = d.sort_values(["MatchDate", "MatchTime"]).reset_index(drop=True)

    d["EloDiff"] = d.HomeElo - d.AwayElo
    d["Form5Diff"] = d.Form5Home - d.Form5Away
    return d

"""Ensure matches from the same date are grouped together."""
def snap(d, i):
    while i > 0 and d.MatchDate[i] == d.MatchDate[i - 1]:
        i -= 1
    return i


def main(csv, outdir):
    os.makedirs(outdir, exist_ok=True)

    d = load(csv)

    #Split chronologically into train/dev/test, ensuring no matches from the same date are split across sets.
    b1, b2 = snap(d, 260), snap(d, 320)
    train, dev = d.iloc[:b1], d.iloc[b1:b2]          # test = d.iloc[b2:] is NOT used
    print(f"train {len(train)} matches, dev {len(dev)} matches (test reserved, not used)")

    scaler = StandardScaler().fit(train[FEATURES])    # fit on training only

    # Make predictions on the development set using a multinomial logistic regression model
    model = LogisticRegression(max_iter=1000, random_state=0)
    model.fit(scaler.transform(train[FEATURES]), train.FTResult)
    proba = model.predict_proba(scaler.transform(dev[FEATURES]))

    #Get predicted probabilities for each class and evaluate the model's performance on the development set.
    cls = list(model.classes_)
    prob_dicts = [{c: float(p[cls.index(c)]) for c in CLASSES} for p in proba]
    y_true = dev.FTResult.tolist()
    y_pred = [max(pd_, key=pd_.get) for pd_ in prob_dicts]

    # Majority class baseline: predict the most common class from the training set for all development matches.
    majority = train.FTResult.value_counts().idxmax()
    maj_acc = accuracy_score(y_true, [majority] * len(y_true))

    # Frequency-based log loss: compute log loss using the class frequencies from the training set as predicted probabilities for all development matches.
    freq = train.FTResult.value_counts(normalize=True).to_dict()
    freq_probs = [freq.get(c, 0.0) for c in cls]
    freq_ll = log_loss(
        y_true,
        [freq_probs] * len(y_true),
        labels=cls
    )

    # Colllect and save evaluation metrics for the development set, including accuracy, macro F1 score, log loss, recall for each class, predicted counts, majority class accuracy, and frequency-based log loss.
    res = {
        "n_train": len(train), "n_dev": len(dev), # number of matches in training matches and development matches
        "dev_accuracy": accuracy_score(y_true, y_pred), # percentage of correct predictions 
        "dev_macro_f1": f1_score(y_true, y_pred, average="macro", labels=CLASSES, zero_division=0),  # macro F1 score across classes (H,D,A)
        "dev_log_loss": log_loss(y_true, proba, labels=cls), # quality of predicted probabilities 
        "dev_recall": {c: recall_score(y_true, y_pred, labels=[c], average="macro", zero_division=0) for c in CLASSES}, # recall for each class (H,D,A)
        "dev_predicted_counts": pd.Series(y_pred).value_counts().to_dict(), # predicted counts for each class
        "majority_class_from_train": majority, # the most common class in the training set
        "dev_majority_accuracy": maj_acc, # accuracy of predicting the majority class
        "dev_log_loss_train_frequencies": freq_ll, # log loss using training set class frequencies as predicted probabilities
        "train_accuracy_NOT_heldout": accuracy_score(train.FTResult.tolist(), model.predict(scaler.transform(train[FEATURES])).tolist()), # accuracy on the training set (not held out)
    }


    # Save development predictions and evaluation metrics to CSV and JSON files, respectively.
    out = dev[["MatchDate", "HomeTeam", "AwayTeam", "HomeElo", "AwayElo", "Form5Home", "Form5Away", "EloDiff", "Form5Diff"]].copy()
    out["P_H"], out["P_D"], out["P_A"] = [[pd_[c] for pd_ in prob_dicts] for c in CLASSES]
    out["pred"], out["actual"] = y_pred, y_true
    out.round(3).to_csv(os.path.join(outdir, "baseline_dev_predictions.csv"), index=False)
    with open(os.path.join(outdir, "baseline_dev_metrics.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)

    print(json.dumps(res, indent=2, default=float))
    print("\nThree example outputs (development matches):")
    print(out.head(3).round(3).to_string(index=False))
    print("\nconfusion (rows = actual, columns = predicted):")
    print(pd.crosstab(pd.Series(y_true, name="actual"), pd.Series(y_pred, name="pred")).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "EPL_2025_2026_Selected.csv",
         sys.argv[2] if len(sys.argv) > 2 else "results")

# In the command line, you can run this script by providing the path to the CSV file.
# EX: python src/baseline.py data/EPL_2025_2026_Selected.csv results/