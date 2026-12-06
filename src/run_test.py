"""FINAL TEST RUN. Run once, after every design choice is frozen.

Usage:
   python src/run_test.py data/reddit_comments_match_data.csv data/reddit_comments.csv results_test/ --nli-cache results/tier3_comment_scores.csv [--force]

Needs baseline.py, tier2.py, tier3.py in the same folder.
Requires: pip install torch transformers vaderSentiment

What it does
  1. Applies the frozen config (CONFIG below): m = 5, same chronological split as the dev runs.
  2. Drops every match with fewer than m qualifying comments from ALL tiers, so all
     tiers are fitted and evaluated on the same matches.
  3. Fits Tier 1 / 2 / 3 on the training matches (train+dev by default, see CONFIG).
  4. Scores the TEST split once: log loss (primary), accuracy, macro F1, per-class recall,
     confusion matrices, frequency and uniform baselines, and paired bootstrap CIs on
     the log-loss difference between tiers.
  5. Saves the fitted models (frozen_models.pkl) for predict_match.py.
  6. Writes test_run_lock.json: status "started" before the test labels are used and
     "completed" after all outputs are saved. Only a completed run blocks a rerun (unless
     --force), so a crash does not lock you out, but the split cannot be quietly re-run
     once results exist. Nothing is printed until the run has completed.
"""
import argparse
import datetime
import hashlib
import json
import os
import pickle
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, recall_score
from sklearn.preprocessing import StandardScaler

import baseline
import tier2 as t2
import tier3 as t3

# ---- FROZEN CONFIG: do not edit after looking at test results ----------------
CONFIG = {
    "m": 5,                          # min qualifying comments per match (all tiers)
    "tier2_logdocs": True,           # True: Tier 2 = Tier 1 + 4 sentiment feats + LogDocs (tier2.py's model)
                                     # False: no LogDocs (the "tier2_vader" condition in tier3.py)
    "final_fit": "train_dev",        # "train_dev" (refit on train+dev) or "train"
    "split_rows": (260, 320),        # snapped to date boundaries, as in baseline.py
    "random_state": 0,
    "shrink_k": t2.SHRINK_K,
    "nli_model": t3.MODEL,
    "nli_hypotheses": t3.HYPOTHESES,
    "nli_max_tokens": t3.MAX_TOKENS,
    "bootstrap_resamples": 2000,
    "bootstrap_seed": 0,
}
CLASSES = ["H", "D", "A"]
CONDITIONS = {                       # name -> (description, features)
    "Tier 1": ("statistics only", baseline.FEATURES),
    # Must match the Tier 2 definition used for the dev comparison (see CONFIG["tier2_logdocs"]).
    "Tier 2": ("statistics + VADER", baseline.FEATURES + t2.SENT_FEATURES
               + (["LogDocs"] if CONFIG["tier2_logdocs"] else [])),
    "Tier 3": ("statistics + DistilRoBERTa NLI", baseline.FEATURES + t3.NLI_FEATURES),
}
# Control (not a headline tier): does comment volume alone explain a Tier 3 gain?
CONTROLS = {"Tier 1 + count": ("statistics + comment count", baseline.FEATURES + ["LogComments"])}


# ---- Shared helpers (also imported by predict_match.py) ------------------------
def build_table(matches_csv, reddit_csv):
    """One row per match with Tier 1 and VADER features, n_comments, sorted like baseline.py."""
    log = {}
    matches = t2.load_matches(matches_csv)
    reddit = t2.load_reddit(reddit_csv, matches, log)
    comments = reddit[reddit.kind == "comment"].copy()

    d = matches.merge(comments.groupby("match_id").size().rename("n_comments"),
                      how="left", on="match_id")
    d["n_comments"] = d.n_comments.fillna(0).astype(int)
    d["LogComments"] = np.log1p(d.n_comments)

    _, sent = t2.build_sentiment_features(reddit)
    d = d.merge(sent[["SentHome", "SentAway", "SentAll", "n_docs"]], how="left", on="match_id")
    for c in ["SentHome", "SentAway", "SentAll", "n_docs"]:
        d[c] = d[c].fillna(0.0)
    d["SentDiff"] = d.SentHome - d.SentAway
    d["LogDocs"] = np.log1p(d.n_docs)          # all posts + comments, as in the dev Tier 2 model

    with tempfile.TemporaryDirectory() as tmp:           # reuse baseline.load() exactly
        p = os.path.join(tmp, "t.csv")
        d.to_csv(p, index=False)
        d = baseline.load(p)
    return d, comments, log


def add_nli(d, comments, match_ids, cache_path):
    """Score comments of the given matches (cached) and append the Tier 3 features."""
    sub = comments[comments.match_id.isin(match_ids)].merge(
        d[["match_id", "HomeTeam", "AwayTeam"]], on="match_id")
    scores = t3.score_comments(sub, cache_path)
    return d.merge(t3.aggregate_nli(scores), how="left", on="match_id")


def fit_model(train, feats, seed):
    sc = StandardScaler().fit(train[feats])
    model = LogisticRegression(max_iter=1000, random_state=seed)
    model.fit(sc.transform(train[feats]), train.FTResult)
    return sc, model


def predict_proba(sc, model, df, feats):
    """Probabilities as an (n, 3) array in the fixed order H, D, A."""
    p = model.predict_proba(sc.transform(df[feats]))
    cls = list(model.classes_)
    return p[:, [cls.index(c) for c in CLASSES]]


def per_match_loss(y, p):
    return -np.log(np.clip(p[np.arange(len(y)), [CLASSES.index(v) for v in y]], 1e-15, 1))


def metrics(y, p):
    pred = [CLASSES[i] for i in p.argmax(axis=1)]
    return {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", labels=CLASSES, zero_division=0),
        "log_loss": float(per_match_loss(y, p).mean()),
        "recall": {c: recall_score(y, pred, labels=[c], average="macro", zero_division=0)
                   for c in CLASSES},
        "predicted_counts": pd.Series(pred).value_counts().to_dict(),
        "confusion_rows_actual_cols_pred": pd.crosstab(
            pd.Series(list(y), name="actual"), pd.Series(pred, name="pred")).to_dict(),
    }


def paired_bootstrap(loss_a, loss_b, n, seed):
    """Mean(loss_a - loss_b) and 95% CI. Negative = model A is better."""
    diff = np.asarray(loss_a) - np.asarray(loss_b)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(axis=1)
    return {"mean_diff": float(diff.mean()),
            "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---- Main ----------------------------------------------------------------------
def main(matches_csv, reddit_csv, outdir, nli_cache=None, force=False):
    os.makedirs(outdir, exist_ok=True)
    lock = os.path.join(outdir, "test_run_lock.json")
    status = json.load(open(lock)) if os.path.exists(lock) else {}
    if status.get("status") == "completed" and not force:
        sys.exit(f"{lock} says the test split was already evaluated. "
                 "Re-running would be test-set peeking. Use --force only to reproduce, "
                 "and report that you did.")
    attempts = status.get("attempts", 0) + 1
    if status.get("status") == "started":
        print(f"WARNING: a previous run started but did not finish (no results were saved or shown). "
              f"This is attempt {attempts}.")
    nli_cache = nli_cache or os.path.join(outdir, "tier3_comment_scores.csv")
    m = CONFIG["m"]

    d, comments, log = build_table(matches_csv, reddit_csv)
    b1, b2 = baseline.snap(d, CONFIG["split_rows"][0]), baseline.snap(d, CONFIG["split_rows"][1])
    d["split"] = ["train"] * b1 + ["dev"] * (b2 - b1) + ["test"] * (len(d) - b2)

    # same filter for every tier
    d["kept"] = d.n_comments >= m
    ids = set(d[d.kept].match_id)
    d = add_nli(d, comments, ids, nli_cache)
    assert np.allclose(d.loc[d.kept, ["NLI_H", "NLI_D", "NLI_A"]].sum(axis=1), 1.0, atol=1e-6)

    fit_splits = ["train", "dev"] if CONFIG["final_fit"] == "train_dev" else ["train"]
    train = d[d.kept & d.split.isin(fit_splits)]
    test = d[d.kept & (d.split == "test")]
    print(f"fit on {len(train)} matches ({'+'.join(fit_splits)}), test on {len(test)} matches (m={m})")

    # drops by club
    drops = pd.concat([t3.drop_by_club(d[d.split == s].assign(n_comments=d.n_comments), (m,)).assign(split=s)
                       for s in ["train", "dev", "test"]])
    drops.to_csv(os.path.join(outdir, "test_drop_by_club.csv"), index=False)

    # fit everything BEFORE touching test labels
    all_conditions = {**CONDITIONS, **CONTROLS}
    fitted = {name: (*fit_model(train, feats, CONFIG["random_state"]), feats)
              for name, (_, feats) in all_conditions.items()}

    def write_status(state):
        with open(lock, "w") as f:
            json.dump({"status": state, "attempts": attempts, "config": CONFIG,
                       "updated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()},
                      f, default=str)
    write_status("started")      # models are fitted; test labels are about to be used

    y = test.FTResult.tolist()
    freq = train.FTResult.value_counts(normalize=True)
    res = {
        "config": CONFIG, "n_fit": len(train), "n_test": len(test),
        "test_dropped_below_m": int(((d.split == "test") & ~d.kept).sum()),
        "cleaning_log": log,
        "baselines": {
            "train_frequency_log_loss": float(per_match_loss(
                y, np.tile([freq.get(c, 1e-9) for c in CLASSES], (len(y), 1))).mean()),
            "uniform_log_loss": float(np.log(3)),
            "majority_accuracy": float(np.mean([v == freq.idxmax() for v in y])),
        },
        "results": {}, "paired_bootstrap_log_loss": {},
    }
    probas, losses = {}, {}
    for name, (sc, model, feats) in fitted.items():
        probas[name] = predict_proba(sc, model, test, feats)
        losses[name] = per_match_loss(y, probas[name])
        res["results"][name] = {"description": all_conditions[name][0], **metrics(y, probas[name])}
    for a, b in [("Tier 2", "Tier 1"), ("Tier 3", "Tier 1"), ("Tier 3", "Tier 2"), ("Tier 3", "Tier 1 + count")]:
        res["paired_bootstrap_log_loss"][f"{a} minus {b}"] = paired_bootstrap(
            losses[a], losses[b], CONFIG["bootstrap_resamples"], CONFIG["bootstrap_seed"])
    
    here = os.path.dirname(os.path.abspath(__file__))
    scripts = [os.path.join(here, f) for f in ["baseline.py", "tier2.py", "tier3.py", "run_test.py"]]
    res["provenance"] = {os.path.basename(p): sha256_file(p) for p in [matches_csv, reddit_csv] + scripts}
    
    with open(os.path.join(outdir, "test_metrics.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)
    out = test[["MatchDate", "HomeTeam", "AwayTeam", "n_comments"]].copy()
    for name, p in probas.items():
        for i, c in enumerate(CLASSES):
            out[f"{name}_P_{c}"] = p[:, i]
    out["actual"] = y
    out.round(3).to_csv(os.path.join(outdir, "test_predictions.csv"), index=False)
    with open(os.path.join(outdir, "frozen_models.pkl"), "wb") as f:
        pickle.dump({"config": CONFIG, "fitted": fitted, "conditions": all_conditions}, f)
    write_status("completed")    # only after every output is saved; results are printed after this

    print(f"\nTEST RESULTS (n={len(test)}; primary metric = log loss, lower is better)")
    print(f"  baselines: train-frequency {res['baselines']['train_frequency_log_loss']:.3f}, "
          f"uniform {np.log(3):.3f}")
    for name, r in res["results"].items():
        print(f"  {name:<15} log loss {r['log_loss']:.3f}  acc {r['accuracy']:.3f}  macro-F1 {r['macro_f1']:.3f}")
    print("paired bootstrap, log-loss difference (negative = first is better):")
    for k, v in res["paired_bootstrap_log_loss"].items():
        print(f"  {k:<32} {v['mean_diff']:+.3f}  95% CI [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("matches_csv")
    ap.add_argument("reddit_csv")
    ap.add_argument("outdir")
    ap.add_argument("--nli-cache", default=None, help="reuse comment scores from the dev run")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    main(a.matches_csv, a.reddit_csv, a.outdir, a.nli_cache, a.force)

