"""Tier 3: zero-shot NLI (cross-encoder/nli-distilroberta-base) on pre-kickoff comments.

Usage:
  python tier3_nli.py selected_matches_with_coverage.csv reddit_comments.csv results/ [m]

Needs tier2.py and baseline.py in the same folder.
Requires: pip install torch transformers   (vaderSentiment optional, for the Tier 2 condition)

Per comment i and match (home H, away A) the NLI model scores four hypotheses
(H wins / draw / A wins / "no prediction"). Softmax over the four entailment logits
gives p_{i,k}, k in {H, D, A, N}. Match level:

    pbar_k = sum_i p_{i,k} / sum_i (1 - p_{i,N}),   k in {H, D, A}   (shares sum to 1)

Features appended to the Tier 1 features: the three shares, the mean p_N and the
comment count (log1p). A match needs >= m qualifying comments (counted after
preprocessing, before any scoring) or it is dropped from ALL conditions, so Tier 1,
Tier 2 and Tier 3 are evaluated on identical matches. m is compared over {5, 10, 20}
on the development split, using train+dev matches only. The test split is not used
and its comments are never scored.
"""

import json
import os
import sys

import numpy as np
import pandas as pd

import baseline
import tier2 as t2

MODEL = "cross-encoder/nli-distilroberta-base"
M_GRID = (5, 10, 20)
M_DEFAULT = 10
MAX_TOKENS = 256
BATCH = 32
TEMPERATURE = 1.0

# Hypotheses: {home}/{away} are filled per match. Wording is a design choice: freeze it
# before looking at dev results.
HYPOTHESES = {
    "H": "{home} will win this match.",
    "D": "This match will end in a draw.",
    "A": "{away} will win this match.",
    "N": "This comment does not predict the result of the match.",
}
TEAM_NAMES = {"Man City": "Manchester City", "Man United": "Manchester United",
              "Nott'm Forest": "Nottingham Forest"}
OUTCOMES = ["H", "D", "A", "N"]
NLI_FEATURES = ["NLI_H", "NLI_D", "NLI_A", "NLI_pN", "LogComments"]


# ---- NLI scoring -------------------------------------------------------------
_MODEL = {}


def entailment_logits(pairs):
    """pairs: list of (premise, hypothesis) -> np.array of entailment logits."""
    if "m" not in _MODEL:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError:
            sys.exit("Tier 3 needs torch and transformers: pip install torch transformers")
        # Loading the model
        tok = AutoTokenizer.from_pretrained(MODEL)
        mod = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
        # Find the entailment label id (the model has three labels: entailment, neutral, contradiction)
        ent = [i for i, l in mod.config.id2label.items() if l.lower().startswith("entail")]
        assert len(ent) == 1, f"cannot find entailment label in {mod.config.id2label}"
        _MODEL.update(m=mod, tok=tok, ent=ent[0], torch=torch)
    mod, tok, ent, torch = (_MODEL[k] for k in ("m", "tok", "ent", "torch"))
    order = np.argsort([len(p[0]) for p in pairs])          # similar lengths per batch
    out = np.zeros(len(pairs))

    # Score in batches, no gradient needed
    with torch.no_grad():
        for s in range(0, len(pairs), BATCH):
            idx = order[s:s + BATCH]
            enc = tok([pairs[i][0] for i in idx], [pairs[i][1] for i in idx],
                      truncation="only_first", max_length=MAX_TOKENS,
                      padding=True, return_tensors="pt")
            # Get the logits for the entailment label and convert to numpy
            out[idx] = mod(**enc).logits[:, ent].numpy()
    return out


def score_comments(comments, cache_path):
    """Return DataFrame match_id, reddit_id, p_H, p_D, p_A, p_N. Cached by (match_id, reddit_id)."""
    key = ["match_id", "reddit_id"]

    # Check cache first, then score only the new comments. Cache is updated after scoring.
    done = pd.read_csv(cache_path) if os.path.exists(cache_path) else pd.DataFrame(columns=key + ["p_" + k for k in OUTCOMES])
    todo = comments.merge(done[key], how="left", on=key, indicator=True)
    todo = todo[todo._merge == "left_only"].drop(columns="_merge")
    
    print(f"NLI: {len(done)} cached, {len(todo)} comments to score ({4 * len(todo)} pairs)")
    
    if len(todo):
        pairs = []
        # Create the premise-hypothesis pairs for each comment and each outcome
        for r in todo.itertuples():
            home, away = TEAM_NAMES.get(r.HomeTeam, r.HomeTeam), TEAM_NAMES.get(r.AwayTeam, r.AwayTeam)
            for k in OUTCOMES:
                pairs.append((r.text, HYPOTHESES[k].format(home=home, away=away)))

        # Convert the logits to probabilities using softmax, and store them in the DataFrame
        logits = entailment_logits(pairs).reshape(len(todo), 4) / TEMPERATURE
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)

        new = todo[key].copy()
        for j, k in enumerate(OUTCOMES):
            new["p_" + k] = p[:, j]
        done = pd.concat([done, new], ignore_index=True)
        done.to_csv(cache_path, index=False)
    return comments[key].merge(done, how="left", on=key)

# Aggregate comment scores into match-level feature
def aggregate_nli(scores):
    """Match-level expectation shares: pbar_k = sum_i p_ik / sum_i (1 - p_iN)."""
    g = scores.groupby("match_id")
    num = g[["p_H", "p_D", "p_A"]].sum()
    den = (1 - scores.p_N).groupby(scores.match_id).sum().clip(lower=1e-9)
    f = num.div(den, axis=0)
    f.columns = ["NLI_H", "NLI_D", "NLI_A"]
    f["NLI_pN"] = g.p_N.mean()
    return f


# ---- Drop analysis -----------------------------------------------------------
def drop_by_club(trainval, m_grid):
    rows = []
    clubs = sorted(set(trainval.HomeTeam) | set(trainval.AwayTeam))
    for m in m_grid:
        low = trainval.n_comments < m
        for c in clubs:
            inv = (trainval.HomeTeam == c) | (trainval.AwayTeam == c)
            rows.append({"m": m, "club": c, "matches": int(inv.sum()),
                         "dropped": int((inv & low).sum())})
    t = pd.DataFrame(rows)
    t["pct_dropped"] = (100 * t.dropped / t.matches).round(1)
    return t


# ---- Main --------------------------------------------------------------------
def main(matches_csv, reddit_csv, outdir, m_final=M_DEFAULT):
    os.makedirs(outdir, exist_ok=True)
    log = {}
    matches = t2.load_matches(matches_csv)
    reddit = t2.load_reddit(reddit_csv, matches, log)

    comments = reddit[reddit.kind == "comment"].copy()
    counts = comments.groupby("match_id").size().rename("n_comments")

    d = matches.merge(counts, how="left", on="match_id")
    d["n_comments"] = d.n_comments.fillna(0).astype(int)
    d["LogComments"] = np.log1p(d.n_comments)

    tmp = os.path.join(outdir, "_tier3_tmp.csv")
    d.to_csv(tmp, index=False)
    d = baseline.load(tmp)
    os.remove(tmp)

    # Split is fixed on the FULL table so dropping matches never moves the test boundary.
    b1, b2 = baseline.snap(d, 260), baseline.snap(d, 320)
    trainval = d.iloc[:b2].copy()                       # test = d.iloc[b2:] never used
    train_idx, dev_idx = set(d.index[:b1]), set(d.index[b1:b2])

    # m comparison: drop counts by club (train+dev only)
    drops = drop_by_club(trainval, M_GRID)
    drops.to_csv(os.path.join(outdir, "tier3_drop_by_club.csv"), index=False)
    drop_summary = {int(m): {"dropped_train": int(((trainval.n_comments < m) & trainval.index.isin(train_idx)).sum()),
                             "dropped_dev": int(((trainval.n_comments < m) & trainval.index.isin(dev_idx)).sum())}
                    for m in M_GRID}
    print("matches dropped per m:", json.dumps(drop_summary))

    # Score comments once, for every train/dev match that survives the smallest m
    keep_ids = set(trainval[trainval.n_comments >= min(M_GRID)].match_id)
    to_score = comments[comments.match_id.isin(keep_ids)].merge(
        trainval[["match_id", "HomeTeam", "AwayTeam"]], on="match_id")
    scores = score_comments(to_score, os.path.join(outdir, "tier3_comment_scores.csv"))
    nli = aggregate_nli(scores)
    trainval = trainval.merge(nli, how="left", on="match_id")
    trainval.index = d.index[:b2]

    shares = trainval[["NLI_H", "NLI_D", "NLI_A"]].dropna().sum(axis=1)
    if len(shares):
        assert np.allclose(shares, 1.0, atol=1e-6), "shares must sum to one"

    # Evaluate each m on the SAME matches for every condition
    conditions = {"tier1": baseline.FEATURES,
                  "tier3_nli": baseline.FEATURES + NLI_FEATURES}
   
    res = {"cleaning_log": log, "drops": drop_summary, "by_m": {}}
    keep_pred = None
    for m in M_GRID:
        kept = trainval[trainval.n_comments >= m]
        tr, dv = kept[kept.index.isin(train_idx)], kept[kept.index.isin(dev_idx)]
        entry = {"n_train": len(tr), "n_dev": len(dv)}
        freq = tr.FTResult.value_counts(normalize=True)
        for name, feats in conditions.items():
            metrics, proba, cls, y_pred = t2.fit_eval(tr, dv, feats)
            entry[name] = metrics
            if m == m_final and name == "tier3_nli":
                keep_pred = (dv, proba, cls, y_pred)
        entry["dev_log_loss_train_frequencies"] = float(
            t2.log_loss(dv.FTResult, [[freq.get(c, 0.0) for c in cls]] * len(dv), labels=cls))
        res["by_m"][str(m)] = entry

    res["m_final"] = m_final
    with open(os.path.join(outdir, "tier3_dev_metrics.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)
    trainval[["match_id", "MatchDate", "HomeTeam", "AwayTeam", "n_comments"] + NLI_FEATURES] \
        .round(4).to_csv(os.path.join(outdir, "tier3_match_features.csv"), index=False)
    if keep_pred is not None:
        dv, proba, cls, y_pred = keep_pred
        out = dv[["MatchDate", "HomeTeam", "AwayTeam", "n_comments"] + NLI_FEATURES].copy()
        for i, c in enumerate(cls):
            out[f"P_{c}"] = proba[:, i]
        out["pred"], out["actual"] = y_pred, dv.FTResult.values
        out.round(3).to_csv(os.path.join(outdir, "tier3_dev_predictions.csv"), index=False)

    summary = {m: {k: (round(v["dev_log_loss"], 4) if isinstance(v, dict) else None)
                   for k, v in e.items() if isinstance(v, dict)} | {"n_dev": e["n_dev"]}
               for m, e in res["by_m"].items()}
    print("dev log loss by m and condition:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "results",
         int(sys.argv[4]) if len(sys.argv) > 4 else M_DEFAULT)

# python src/tier3.py data/reddit_comments_match_data.csv data/reddit_comments.csv results/