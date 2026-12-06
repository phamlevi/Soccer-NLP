"""Tier 2: Tier 1 statistics + VADER sentiment from pre-kickoff Reddit text.

Usage:
  python tier2_vader.py selected_matches_with_coverage.csv reddit_comments.csv results/

Pipeline
  1. Slim the match table to the columns Tier 1/2 need (MatchID is the join key).
  2. Filter + clean Reddit rows (pre-kickoff only, no boilerplate/dupes/removed text).
  3. Score each row with VADER (compound score), aggregate per match and source group.
  4. Fit the same multinomial logistic regression as baseline.py on the same
     chronological split, with and without sentiment, and score the DEV split only.
     The test split is never touched.

Requires: pip install vaderSentiment   (baseline.py must sit in the same folder)
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, recall_score
from sklearn.preprocessing import StandardScaler

import baseline  # reuse load(), snap(), CLASSES so the split is identical to Tier 1

CLASSES = baseline.CLASSES
TIER1_FEATURES = baseline.FEATURES
SENT_FEATURES = ["SentHome", "SentAway", "SentDiff", "SentAll"]

# ---- Columns kept from selected_matches_with_coverage.csv --------------------
# Dropped on purpose: in-match/post-match stats (goals, shots, fouls, cards,
# corners, HT*, TotalGoals) are leakage; odds/handicap/Over-Under belong to a
# later tier; Form3 duplicates Form5; C_* columns are empty; the n_reddit_*
# coverage counts are recomputed from the filtered text.
MATCH_COLS = ["MatchID", "MatchDate", "MatchTime", "HomeTeam", "AwayTeam",
              "HomeElo", "AwayElo", "Form5Home", "Form5Away", "FTResult",
              "KickoffUTC"]

# ---- Reddit columns kept -----------------------------------------------------
REDDIT_COLS = ["match_id", "reddit_id", "kind", "source_group", "created_utc",
               "hours_to_kickoff", "relevance_reason", "text_clean", "text_raw", "clean_ext",
               "text_sha256", "exact_text_repeat_in_match"]

MAX_HOURS_BEFORE = 12.0   # collection window is 12h before kickoff
MIN_CHARS = 3
SHRINK_K = 0              # shrinks a group mean toward 0 when it has few documents (0 = plain mean). Can try SHRINK = 5
RECLEAN = False           # False: trust the pre-cleaned text column; True: also run clean_text()
TEXT_COL = "text_clean"   # pre-cleaned column in reddit_comments.csv (falls back to text_raw)

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MD_LINK_RE = re.compile(r"\[([^\]]*)\]\((?:https?://)?[^)]*\)")
BOILERPLATE_RE = re.compile(
    r"This post contains content not supported on old Reddit\.?\s*(Click here to view the full post)?",
    re.I)
REMOVED = {"", "[deleted]", "[removed]", "deleted", "removed", "nan"}
THREAD_TITLE_RE = re.compile(
    r"^\s*(pre[- ]?match|post[- ]?match|match)\s+thread|^\s*daily\s+discussion", re.I)
BOT_RE = re.compile(r"i am a bot|^\s*\*\*?automod|this action was performed automatically", re.I)


# ---- Cleaning ----------------------------------------------------------------
def clean_text(s):
    """Light cleaning only: VADER uses capitalisation, punctuation and emoticons,
    so no lower-casing and no punctuation stripping."""
    if not isinstance(s, str):
        return ""
    s = MD_LINK_RE.sub(r"\1", s)
    s = BOILERPLATE_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = re.sub(r"&amp;|&gt;|&lt;|&#x200B;", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def load_matches(path):
    m = pd.read_csv(path, usecols=lambda c: c in MATCH_COLS)
    m = m.rename(columns={"MatchID": "match_id"})
    m["KickoffUTC"] = pd.to_datetime(m["KickoffUTC"], utc=True)
    return m


def load_reddit(path, matches, log):
    r = pd.read_csv(path, usecols=lambda c: c in REDDIT_COLS)
    log["reddit_rows_raw"] = len(r)

    # 1. only matches we model
    r = r[r.match_id.isin(matches.match_id)]
    log["after_match_join"] = len(r)

    # 2. point-in-time: strictly before kickoff, inside the 12h window
    ko = matches.set_index("match_id")["KickoffUTC"]
    created = pd.to_datetime(r["created_utc"], unit="s", utc=True)
    before = created < r.match_id.map(ko)
    r = r[before & (r.hours_to_kickoff > 0) & (r.hours_to_kickoff <= MAX_HOURS_BEFORE)].copy()
    log["after_pre_kickoff_window"] = len(r)

    # 3. text cleaning
    base = r[TEXT_COL].where(r[TEXT_COL].notna(), r["text_raw"]).fillna("").astype(str)
    r["text"] = base.map(clean_text) if RECLEAN else \
        base.map(lambda t: re.sub(r"\s+", " ", BOILERPLATE_RE.sub(" ", t)).strip())
    r = r[~r.text.str.lower().isin(REMOVED) & (r.text.str.len() >= MIN_CHARS)]
    log["after_empty_removed"] = len(r)

    # 4. boilerplate threads and bots
    is_thread = (r.kind == "post") & r.text.str.match(THREAD_TITLE_RE)
    r = r[~is_thread & ~r.text.str.contains(BOT_RE)]
    log["after_threads_bots"] = len(r)

    # 5. duplicates (flagged by the dataset, plus same text inside one match)
    if "exact_text_repeat_in_match" in r:
        r = r[~r.exact_text_repeat_in_match.astype(str).str.lower().eq("true")]
    r = r.drop_duplicates(["match_id", "text_sha256"])
    log["after_dedupe"] = len(r)

    log["source_group_counts"] = r.source_group.value_counts().to_dict()
    log["relevance_reason_counts"] = r.relevance_reason.value_counts().to_dict()
    return r.reset_index(drop=True)


# ---- VADER -------------------------------------------------------------------
def score_vader(texts):
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except ImportError:
        sys.exit("vaderSentiment is not installed. Run: pip install vaderSentiment")
    sia = SentimentIntensityAnalyzer()
    return np.array([sia.polarity_scores(t)["compound"] for t in texts])


def shrunk_mean(x, k=SHRINK_K):
    return x.sum() / (len(x) + k) if k else x.mean()


def build_sentiment_features(r):
    r = r.copy()
    r["compound"] = score_vader(r.text.tolist())
    g = r.groupby(["match_id", "source_group"]).compound.apply(shrunk_mean).unstack()
    f = pd.DataFrame(index=r.match_id.unique())
    f["SentHome"] = g.get("home_club")
    f["SentAway"] = g.get("away_club")
    f["SentAll"] = r.groupby("match_id").compound.apply(shrunk_mean)
    f["n_docs"] = r.groupby("match_id").size()
    f.index.name = "match_id"
    return r, f


# ---- Modelling ---------------------------------------------------------------
def fit_eval(train, dev, feats):
    sc = StandardScaler().fit(train[feats])
    model = LogisticRegression(max_iter=1000, random_state=0)
    model.fit(sc.transform(train[feats]), train.FTResult)
    proba = model.predict_proba(sc.transform(dev[feats]))
    cls = list(model.classes_)
    y_true = dev.FTResult.tolist()
    y_pred = [cls[i] for i in proba.argmax(axis=1)]
    return {
        "features": feats,
        "dev_accuracy": accuracy_score(y_true, y_pred),
        "dev_macro_f1": f1_score(y_true, y_pred, average="macro", labels=CLASSES, zero_division=0),
        "dev_log_loss": log_loss(y_true, proba, labels=cls),
        "dev_recall": {c: recall_score(y_true, y_pred, labels=[c], average="macro", zero_division=0)
                       for c in CLASSES},
        "dev_predicted_counts": pd.Series(y_pred).value_counts().to_dict(),
    }, proba, cls, y_pred


def main(matches_csv, reddit_csv, outdir):
    os.makedirs(outdir, exist_ok=True)
    log = {}

    matches = load_matches(matches_csv)
    reddit = load_reddit(reddit_csv, matches, log)
    scored, sent = build_sentiment_features(reddit)

    d = matches.merge(sent, how="left", on="match_id")
    log["matches_total"] = len(d)
    log["matches_with_text"] = int(d.n_docs.notna().sum())
    d["n_docs"] = d.n_docs.fillna(0)
    for c in ["SentHome", "SentAway", "SentAll"]:
        d[c] = d[c].fillna(0.0)          # no text -> neutral
    d["SentDiff"] = d.SentHome - d.SentAway
    d["LogDocs"] = np.log1p(d.n_docs)

    # identical ordering/features to Tier 1, then identical split
    tmp = os.path.join(outdir, "_tier2_matches_tmp.csv")
    d.to_csv(tmp, index=False)
    d = baseline.load(tmp)
    os.remove(tmp)

    b1, b2 = baseline.snap(d, 260), baseline.snap(d, 320)
    train, dev = d.iloc[:b1], d.iloc[b1:b2]      # test = d.iloc[b2:] is NOT used
    print(f"train {len(train)}, dev {len(dev)} (test reserved, not used)")

    res = {"cleaning_log": log, "n_train": len(train), "n_dev": len(dev)}
    # four variants: the volume-only control separates "language" from "how much people talk"
    res["tier1"], _, _, _ = fit_eval(train, dev, TIER1_FEATURES)
    res["tier1_plus_volume"], _, _, _ = fit_eval(train, dev, TIER1_FEATURES + ["LogDocs"])
    res["tier1_plus_sentiment"], _, _, _ = fit_eval(train, dev, TIER1_FEATURES + SENT_FEATURES)
    res["tier2_vader"], proba, cls, y_pred = fit_eval(train, dev, TIER1_FEATURES + SENT_FEATURES + ["LogDocs"])

    freq = train.FTResult.value_counts(normalize=True)
    res["dev_log_loss_train_frequencies"] = log_loss(
        dev.FTResult, [[freq.get(c, 0.0) for c in cls]] * len(dev), labels=cls)

    # outputs
    d[["match_id", "MatchDate", "HomeTeam", "AwayTeam", "n_docs"] + SENT_FEATURES + ["LogDocs"]] \
        .round(4).to_csv(os.path.join(outdir, "tier2_match_features.csv"), index=False)
    scored[["match_id", "reddit_id", "kind", "source_group", "hours_to_kickoff", "compound"]] \
        .to_csv(os.path.join(outdir, "tier2_scored_documents.csv"), index=False)
    out = dev[["MatchDate", "HomeTeam", "AwayTeam"] + SENT_FEATURES].copy()
    for i, c in enumerate(cls):
        out[f"P_{c}"] = proba[:, i]
    out["pred"], out["actual"] = y_pred, dev.FTResult.values
    out.round(3).to_csv(os.path.join(outdir, "tier2_dev_predictions.csv"), index=False)
    with open(os.path.join(outdir, "tier2_dev_metrics.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)

    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "results")

# python src/tier2.py data/reddit_comments_match_data.csv data/reddit_comments.csv results/