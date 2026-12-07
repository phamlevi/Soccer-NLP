r"""Qualitative + descriptive error analysis of the frozen test run. Read-only: nothing is refit.

Usage (from the project folder):
  python src\error_analysis.py --summary-only --test-dir results_test
  python src\error_analysis.py --test-dir results_test --matches data\reddit_comments_match_data.csv --reddit data\reddit_comments.csv --nli-cache results\tier3_comment_scores.csvNeeds run_test.py, baseline.py, tier2.py, tier3.py next to it, and vaderSentiment installed.
Writes results_test/error_analysis/*.csv (utf-8-sig, opens in Excel) and error_analysis.md.

Everything that defines a category is a constant below. Fix them (commit this file) BEFORE
reading the outputs; sampling uses SEED so the same cases come out every time. This is
descriptive: with ~50 test matches, read counts as counts, not as significance tests.

Categories
  1 Draws          do the models ever predict D, and does text (Tier 2/3) change that?
  2 Flips          Tier 2 or 3 changes Tier 1's predicted class: wrong->correct, correct->wrong
                   (+ the comments that most plausibly drove it, for reading)
  3 Scorer fails   VADER vs NLI disagreements (N_DISAGREE comments) and tagged comments
                   (sarcasm, football slang, banter, club-colour words, emoji, non-English)
  4 Confident errors  matches with the highest log loss
  5 Sparsity       error by comment volume and by club size
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

# ---- FIXED BEFORE INSPECTING RESULTS ------------------------------------------------
SEED = 0
N_PER = 5                  # cases per category (draws, confident errors)
N_FLIPS = 3                # matches per flip type per tier
N_TAG = 3                  # comments per scorer-failure tag
N_DISAGREE = 20            # VADER vs NLI disagreement comments
VADER_MIN = 0.40           # |VADER compound| needed to call a comment polar
NLI_MIN = 0.20             # |own-team lean| needed to call the NLI reading polar
VOLUME_BINS = [5, 10, 25, 100, 10 ** 9]
VOLUME_LABELS = ["5-9", "10-24", "25-99", "100+"]
READ_K = 2                 # comments shown per label per sampled match
TEXT_CHARS = 400
CLASSES = ["H", "D", "A"]
TIERS = ["Tier 1", "Tier 2", "Tier 3"]

EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF☀-➿\U0001F000-\U0001F2FF]")
FOREIGN_STOP = {"el", "la", "los", "las", "que", "por", "para", "con", "una", "pero", "não", "nao",
                "uma", "der", "die", "das", "und", "nicht", "ist", "les", "des", "est", "pas",
                "pour", "dans", "che", "sono", "della", "och", "att", "det", "een", "het"}
TAG_PATTERNS = {   # heuristic keyword lists: they find candidates, you do the judging by reading
    "sarcasm": re.compile(r"/s\b|\byeah,? right\b|\boh,? great\b|\bwhat a (surprise|shock)\b|"
                          r"\bsure,? (jan|buddy|mate)\b|\bthanks a lot\b|\bgreat job\b|\blove (how|that)\b", re.I),
    "slang": re.compile(r"\b(banger|bangers|bottled?|bottling|cooked|mid|clinical|rubbish|shite?|gaffer|"
                        r"unreal|fraud|nutmeg|worldie|sacked?|park(ed)? the bus|clean sheet|proper)\b", re.I),
    "banter": re.compile(r"\b(cope|seethe|mald|bottlers?|bitter|scouse|spuds?|sheep|glory hunters?|plastic|"
                         r"lmao|lmfao|lol|haha|salty)\b", re.I),
    "club_colour": re.compile(r"\b(red|reds|blue|blues|white|whites|claret|black|yellow|orange|toffees|"
                              r"magpies|cherries|seagulls|hammers|gunners)\b", re.I),
}


def tags_for(text):
    out = [k for k, rx in TAG_PATTERNS.items() if rx.search(text)]
    if EMOJI_RE.search(text):
        out.append("emoji")
    letters = [c for c in text if c.isalpha()]
    ascii_share = sum(c.isascii() for c in letters) / len(letters) if letters else 1.0
    words = re.findall(r"[^\W\d_]+", text.lower())
    if ascii_share < 0.85 or sum(w in FOREIGN_STOP for w in words) >= 2:
        out.append("non_english")
    return ";".join(out)


# ---- helpers --------------------------------------------------------------------------
def sample(df, n=N_PER):
    df = df.sort_values(df.columns[0]).reset_index(drop=True) if len(df) else df
    return df.sample(n=min(n, len(df)), random_state=SEED) if len(df) else df


def quotes(df, group_cols, line):
    """Readable text block: one heading per group, one line per comment."""
    out = []
    for key, g in df.groupby(group_cols, sort=False):
        out.append("- " + " | ".join(map(str, key if isinstance(key, tuple) else [key])))
        out += ["    " + line(c) for _, c in g.iterrows()]
    return "\n".join(out) if out else "(none)"


def show(df):
    return df.to_string(index=False) if len(df) else "(none)"


def print_summary(test_dir):
    with open(os.path.join(test_dir, "test_metrics.json")) as f:
        res = json.load(f)
    b = res["baselines"]
    print(f"TEST RESULTS (n={res['n_test']}, fitted on {res['n_fit']} matches, "
          f"{res['test_dropped_below_m']} test matches dropped below m={res['config']['m']})")
    print(f"  baselines: train-frequency log loss {b['train_frequency_log_loss']:.3f}, "
          f"uniform {b['uniform_log_loss']:.3f}, majority accuracy {b['majority_accuracy']:.3f}")
    for name, r in res["results"].items():
        print(f"  {name:<15} log loss {r['log_loss']:.3f}  acc {r['accuracy']:.3f}  "
              f"macro-F1 {r['macro_f1']:.3f}  recall H/D/A "
              f"{r['recall']['H']:.2f}/{r['recall']['D']:.2f}/{r['recall']['A']:.2f}")
    print("paired bootstrap, log-loss difference (negative = first is better):")
    for k, v in res["paired_bootstrap_log_loss"].items():
        print(f"  {k:<32} {v['mean_diff']:+.3f}  95% CI [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")


def load_everything(a):
    import baseline
    import run_test as rt
    import tier2 as t2

    d, comments, _ = rt.build_table(a.matches, a.reddit)
    b1 = baseline.snap(d, rt.CONFIG["split_rows"][0])
    b2 = baseline.snap(d, rt.CONFIG["split_rows"][1])
    d["split"] = ["train"] * b1 + ["dev"] * (b2 - b1) + ["test"] * (len(d) - b2)

    preds = pd.read_csv(os.path.join(a.test_dir, "test_predictions.csv"), parse_dates=["MatchDate"])
    test = preds.merge(d[["match_id", "MatchDate", "HomeTeam", "AwayTeam"]],
                       on=["MatchDate", "HomeTeam", "AwayTeam"], how="left")
    assert test.match_id.notna().all(), "could not match test_predictions.csv rows to the match table"
    test["match"] = test.MatchDate.dt.date.astype(str) + " " + test.HomeTeam + " v " + test.AwayTeam

    idx = test.actual.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    for t in TIERS:
        P = test[[f"{t}_P_{c}" for c in CLASSES]].to_numpy()
        test[f"{t}_pred"] = [CLASSES[i] for i in P.argmax(axis=1)]
        test[f"{t}_correct"] = test[f"{t}_pred"] == test.actual
        # probabilities were saved rounded to 3 decimals, so floor at 0.001
        test[f"{t}_loss"] = -np.log(np.clip(P[np.arange(len(P)), idx], 1e-3, 1))

    tc = comments[comments.match_id.isin(test.match_id)].copy()
    nli = pd.read_csv(a.nli_cache)[["match_id", "reddit_id", "p_H", "p_D", "p_A", "p_N"]]
    tc = tc.merge(nli, how="left", on=["match_id", "reddit_id"])
    if tc.p_H.isna().any():
        print(f"WARNING: {int(tc.p_H.isna().sum())} test comments have no NLI score in {a.nli_cache}")
    tc["vader"] = t2.score_vader(tc.text.tolist())
    own = tc.source_group.map({"home_club": "H", "away_club": "A"})
    opp = tc.source_group.map({"home_club": "A", "away_club": "H"})
    tc["own_lean"] = [r[f"p_{o}"] - r[f"p_{p}"] if isinstance(o, str) else np.nan
                      for (_, r), o, p in zip(tc.iterrows(), own, opp)]
    tc["tags"] = tc.text.map(tags_for)
    return d, test, tc


def comment_rows(g, labelled, meta):
    rows = []
    for label, sub in labelled:
        for _, c in sub.iterrows():
            rows.append({**meta, "label": label, "source_group": c.source_group, "vader": round(c.vader, 3),
                         "p_H": round(c.p_H, 3), "p_D": round(c.p_D, 3), "p_A": round(c.p_A, 3),
                         "p_N": round(c.p_N, 3), "tags": c.tags, "text": c.text[:TEXT_CHARS]})
    return rows


# ---- categories -----------------------------------------------------------------------
def cat_draws(test):
    n_draw = int((test.actual == "D").sum())
    rows = []
    for t in TIERS:
        pd_ = test[f"{t}_pred"] == "D"
        rows.append({"tier": t, "actual_draws": n_draw, "predicted_draws": int(pd_.sum()),
                     "draws_caught": int((pd_ & (test.actual == "D")).sum()),
                     "mean_P_D_actual_draws": round(test.loc[test.actual == "D", f"{t}_P_D"].mean(), 3),
                     "mean_P_D_other": round(test.loc[test.actual != "D", f"{t}_P_D"].mean(), 3)})
    summary = pd.DataFrame(rows)
    text = []
    for t in ["Tier 2", "Tier 3"]:
        dP = test[f"{t}_P_D"] - test["Tier 1_P_D"]
        text.append({"tier": t, "mean_dP_D_vs_T1_on_draws": round(dP[test.actual == "D"].mean(), 3),
                     "mean_dP_D_vs_T1_other": round(dP[test.actual != "D"].mean(), 3),
                     "matches_where_D_prediction_differs_from_T1": int(((test[f"{t}_pred"] == "D") !=
                                                                         (test["Tier 1_pred"] == "D")).sum())})
    cols = ["match", "actual"] + [f"{t}_{x}" for t in TIERS for x in ("P_D", "pred")]
    return summary, pd.DataFrame(text), sample(test.loc[test.actual == "D", cols])


def cat_flips(test, tc):
    counts, match_rows, read_rows = [], [], []
    for t in ["Tier 2", "Tier 3"]:
        flip = test[f"{t}_pred"] != test["Tier 1_pred"]
        w2c = flip & ~test["Tier 1_correct"] & test[f"{t}_correct"]
        c2w = flip & test["Tier 1_correct"] & ~test[f"{t}_correct"]
        counts.append({"tier": t, "flips": int(flip.sum()), "wrong_to_correct": int(w2c.sum()),
                       "correct_to_wrong": int(c2w.sum()), "wrong_to_wrong": int((flip & ~w2c & ~c2w).sum())})
        for kind, mask in [("wrong_to_correct", w2c), ("correct_to_wrong", c2w)]:
            sub = sample(test.loc[mask, ["match", "match_id", "actual", "Tier 1_pred", f"{t}_pred",
                                         "Tier 1_P_H", "Tier 1_P_D", "Tier 1_P_A",
                                         f"{t}_P_H", f"{t}_P_D", f"{t}_P_A", "n_comments"]], N_FLIPS)
            for _, m in sub.iterrows():
                g = tc[tc.match_id == m.match_id]
                means = g.groupby("source_group").vader.agg(["mean", "size"])
                match_rows.append({"tier": t, "flip": kind, **m.drop("match_id").to_dict(),
                                   "home_club_vader_mean": round(means["mean"].get("home_club", np.nan), 3),
                                   "away_club_vader_mean": round(means["mean"].get("away_club", np.nan), 3),
                                   "n_home_club": int(means["size"].get("home_club", 0)),
                                   "n_away_club": int(means["size"].get("away_club", 0))})
                meta = {"tier": t, "flip": kind, "match": m.match, "actual": m.actual,
                        "tier1_pred": m["Tier 1_pred"], "new_pred": m[f"{t}_pred"]}
                if t == "Tier 2":
                    lab = [("most_positive_vader", g.nlargest(READ_K, "vader")),
                           ("most_negative_vader", g.nsmallest(READ_K, "vader"))]
                else:
                    lab = [("supports_new_pred", g.nlargest(READ_K, f"p_{m[f'{t}_pred']}")),
                           ("supports_tier1_pred", g.nlargest(READ_K, f"p_{m['Tier 1_pred']}")),
                           ("supports_actual", g.nlargest(READ_K, f"p_{m.actual}"))]
                read_rows += comment_rows(g, lab, meta)
    return pd.DataFrame(counts), pd.DataFrame(match_rows), pd.DataFrame(read_rows)


def cat_scorer(tc):
    polar = (tc.vader.abs() >= VADER_MIN) & (tc.own_lean.abs() >= NLI_MIN)
    dis = tc[polar & (np.sign(tc.vader) != np.sign(tc.own_lean))].copy()
    dis["disagreement"] = np.minimum(dis.vader.abs(), dis.own_lean.abs())
    dis = dis.sort_values(["match_id", "reddit_id"])
    dis_s = dis.sample(n=min(N_DISAGREE, len(dis)), random_state=SEED) if len(dis) else dis
    cols = ["match_id", "source_group", "vader", "own_lean", "p_H", "p_D", "p_A", "p_N", "tags", "text"]
    dis_out = dis_s[cols].round(3).assign(text=lambda x: x.text.str[:TEXT_CHARS])

    tagged = []
    for tag in list(TAG_PATTERNS) + ["emoji", "non_english"]:
        has = tc[tc.tags.str.split(";").map(lambda x: tag in x)].sort_values(["match_id", "reddit_id"])
        s = has.sample(n=min(N_TAG, len(has)), random_state=SEED) if len(has) else has
        for _, c in s.iterrows():
            tagged.append({"tag": tag, "match_id": c.match_id, "source_group": c.source_group,
                           "vader": round(c.vader, 3), "own_lean": round(c.own_lean, 3) if pd.notna(c.own_lean) else "",
                           "p_H": round(c.p_H, 3), "p_D": round(c.p_D, 3), "p_A": round(c.p_A, 3),
                           "p_N": round(c.p_N, 3), "text": c.text[:TEXT_CHARS]})
    prev = pd.DataFrame([{"tag": tag, "test_comments_with_tag": int(tc.tags.str.split(";").map(lambda x: tag in x).sum()),
                          "of_disagreement_sample": int(dis_out.tags.str.split(";").map(lambda x: tag in x).sum())}
                         for tag in list(TAG_PATTERNS) + ["emoji", "non_english"]])
    info = {"test_comments": len(tc), "polar_both": int(polar.sum()), "disagreements": len(dis),
            "sampled": len(dis_out)}
    return info, prev, dis_out, pd.DataFrame(tagged)


def cat_confident(test):
    rows = []
    for t in TIERS:
        rows.append(test.nlargest(N_PER, f"{t}_loss").assign(ranked_by=t))
    top = pd.concat(rows)
    out = top.groupby("match", sort=False).agg(actual=("actual", "first"), n_comments=("n_comments", "first"),
                                                in_top10_of=("ranked_by", lambda x: ", ".join(x))).reset_index()
    full = test.set_index("match")
    for t in TIERS:
        out[f"{t}_pred"] = out.match.map(full[f"{t}_pred"])
        out[f"{t}_P_actual"] = out.match.map(np.exp(-full[f"{t}_loss"])).round(3)
        out[f"{t}_loss"] = out.match.map(full[f"{t}_loss"]).round(3)
    return out.sort_values("Tier 3_loss", ascending=False)


def cat_sparsity(d, test):
    test = test.copy()
    test["volume"] = pd.cut(test.n_comments, VOLUME_BINS, right=False, labels=VOLUME_LABELS)
    vol = test.groupby("volume", observed=True).agg(
        matches=("match", "size"),
        **{f"{t}_loss": (f"{t}_loss", "mean") for t in TIERS},
        **{f"{t}_acc": (f"{t}_correct", "mean") for t in TIERS}).round(3).reset_index()

    trd = d[d.split != "test"]
    long = pd.concat([trd[["HomeTeam", "n_comments"]].rename(columns={"HomeTeam": "club"}),
                      trd[["AwayTeam", "n_comments"]].rename(columns={"AwayTeam": "club"})])
    size = long.groupby("club").n_comments.mean().rename("club_mean_comments_train_dev")
    terc = pd.qcut(size.rank(method="first"), 3, labels=["small", "medium", "large"]).rename("club_size")
    ent = pd.concat([test.assign(club=test.HomeTeam), test.assign(club=test.AwayTeam)])
    agg = {"test_matches": ("match", "size"), **{f"{t}_loss": (f"{t}_loss", "mean") for t in TIERS},
           **{f"{t}_acc": (f"{t}_correct", "mean") for t in TIERS}}
    club = ent.groupby("club").agg(**agg).join(size).join(terc).round(3).reset_index() \
              .sort_values("club_mean_comments_train_dev")
    tier = ent.join(terc, on="club").groupby("club_size", observed=True).agg(**agg).round(3).reset_index()
    return vol, club, tier


# ---- main -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-dir", default="results_test")
    ap.add_argument("--summary-only", action="store_true", help="just print the saved test metrics and exit")
    ap.add_argument("--matches")
    ap.add_argument("--reddit")
    ap.add_argument("--nli-cache")
    a = ap.parse_args()
    print_summary(a.test_dir)
    if a.summary_only:
        return
    if not (a.matches and a.reddit and a.nli_cache):
        ap.error("--matches, --reddit and --nli-cache are required unless --summary-only")

    out = os.path.join(a.test_dir, "error_analysis")
    os.makedirs(out, exist_ok=True)
    d, test, tc = load_everything(a)
    save = lambda df, name: df.to_csv(os.path.join(out, name), index=False, encoding="utf-8-sig")
    md = [f"# Error analysis (seed {SEED}, {len(test)} test matches, {len(tc)} test comments)\n",
          "Descriptive only. Cell counts are small; do not read them as significance tests.\n"]

    s, t_eff, sm = cat_draws(test)
    save(sm, "1_draws_sample.csv")
    md += ["## 1. Draws", "```", show(s), "", show(t_eff), "", show(sm), "```"]

    cnt, fm, fr = cat_flips(test, tc)
    save(fm, "2_flips_matches.csv"); save(fr, "2_flips_comments_to_read.csv")
    md += ["## 2. Prediction flips vs Tier 1", "```", show(cnt), "```",
           "Comments to read, per sampled match (what to look for: does the comment really support the new pick?):", "```",
           quotes(fr, ["tier", "flip", "match", "actual", "tier1_pred", "new_pred"],
                  lambda c: f"[{c.label}; {c.source_group}; vader {c.vader:+.2f}; NLI H/D/A {c.p_H:.2f}/{c.p_D:.2f}/{c.p_A:.2f}] {c.text[:250]}"),
           "```"]

    info, prev, dis, tagged = cat_scorer(tc)
    save(dis, "3_vader_vs_nli_disagreements.csv"); save(tagged, "3_tagged_comments.csv")
    md += ["## 3. Scorer failures", f"Disagreement rule: |VADER| >= {VADER_MIN}, |own-team NLI lean| >= {NLI_MIN}, "
           f"opposite signs ('own team' = the club whose subreddit the comment is in; r/soccer comments excluded).",
           "```", json.dumps(info), "", show(prev), "```",
           "VADER vs NLI disagreements (why did they differ?):", "```",
           "\n".join(f"[{c.source_group}; vader {c.vader:+.2f}; own-team NLI lean {c.own_lean:+.2f}; {c.tags}] {c.text[:250]}"
                    for _, c in dis.iterrows()), "```",
           "Tagged examples:", "```",
           quotes(tagged, ["tag"], lambda c: f"[vader {c.vader:+.2f}; NLI H/D/A {c.p_H:.2f}/{c.p_D:.2f}/{c.p_A:.2f}] {c.text[:250]}"),
           "```"]

    conf = cat_confident(test)
    save(conf, "4_confident_errors.csv")
    md += ["## 4. Confident errors (top 5 log loss per tier)", "```", show(conf), "```"]

    vol, club, tier = cat_sparsity(d, test)
    save(vol, "5_sparsity_by_volume.csv"); save(club, "5_sparsity_by_club.csv")
    md += ["## 5. Data sparsity", "```", show(vol), "", show(tier), "", show(club), "```"]

    with open(os.path.join(out, "error_analysis.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"\nwritten to {out}")
    print("\n".join(md[2:]))


if __name__ == "__main__":
    main()