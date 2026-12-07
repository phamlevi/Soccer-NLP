#!/usr/bin/env python3
"""Pretty-print experiment results (CSV / TSV / JSON) to the terminal.

Works on any number of files. Nothing is hard-coded to specific column names,
model names or class labels; structure is detected from the data itself.

Usage:
    python src/print_result.py results/                       # every csv/tsv/json under a folder
    python src/print_result.py "runs/*/metrics.json" dev.csv  # globs and files mix freely
    python src/print_result.py results/ --summary             # + one combined table across all files
    python src/print_result.py dev.csv --group-by m --sort log_loss
    python src/print_result.py results/ --no-color --decimals 4

CSV rules
    * non-numeric columns (e.g. model)  -> row labels
    * numeric columns                   -> metrics (columns like n_train show as integers)
    * --group-by COL (default: "m" if present) -> one table per value, plus a mean-across-groups table
    * metrics with loss/error/mae/rmse/... in the name are treated as lower-is-better

JSON rules
    * dict of dicts with numeric fields (e.g. "results": {model: {...}})  -> metrics table
        - nested numeric dicts (e.g. recall: {H:..}) are expanded into columns
        - "*count*" dicts are shown as separate count tables
        - dict-of-dict numeric grids under a key containing "confusion" -> confusion matrices
    * dicts whose values hold a 2-number CI (e.g. {"mean_diff":..,"ci95":[lo,hi]}) -> comparison table
    * a list of dicts -> records table
    * everything else (config, baselines, logs, hashes, ...) -> indented key/value view
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import shutil
import sys
from collections import OrderedDict

# ----------------------------------------------------------------- styling
USE_COLOR = sys.stdout.isatty()
ANSI = re.compile(r"\033\[[0-9;]*m")


def c(text, code):
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else str(text)


bold = lambda t: c(t, "1")
green = lambda t: c(t, "32")
red = lambda t: c(t, "31")
yellow = lambda t: c(t, "33")
dim = lambda t: c(t, "2")
cyan = lambda t: c(t, "36")


def vlen(s):
    return len(ANSI.sub("", str(s)))


def pad(s, width, align="<"):
    s = str(s)
    gap = width - vlen(s)
    if gap <= 0:
        return s
    return s + " " * gap if align == "<" else " " * gap + s


def term_width():
    return shutil.get_terminal_size((100, 24)).columns


def banner(title):
    line = "=" * min(max(term_width(), 60), 110)
    print("\n" + bold(line))
    print(bold(f" {title}"))
    print(bold(line))


def section(title):
    w = min(max(term_width(), 60), 110)
    print("\n" + bold(cyan(f"-- {title} ")) + dim("-" * max(0, w - vlen(title) - 4)))


# ------------------------------------------------------------ number logic
LOWER_BETTER = ("loss", "error", "err", "mae", "mse", "rmse", "brier",
                "perplexity", "ece", "wer", "cer", "nll")
COUNT_LIKE = re.compile(r"(^n$|^n_|^num|count|^size|samples|rows|^m$)", re.I)


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def is_nan(v):
    return isinstance(v, float) and math.isnan(v)


def lower_better(name):
    n = str(name).lower()
    return any(h in n for h in LOWER_BETTER)


def count_like(name):
    return bool(COUNT_LIKE.search(str(name)))


def fmt(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return f"{v:,}" if abs(v) >= 10000 else str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        return f"{v:.{nd}f}"
    return str(v)


# ------------------------------------------------------------------ tables
def print_grid(headers, rows, aligns):
    widths = [vlen(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], vlen(cell))
    sep = "  "
    print(sep.join(bold(pad(h, widths[i], aligns[i])) for i, h in enumerate(headers)))
    print(sep.join("-" * w for w in widths))
    for r in rows:
        print(sep.join(pad(cell, widths[i], aligns[i]) for i, cell in enumerate(r)))


def grid_width(headers, rows):
    widths = [vlen(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], vlen(cell))
    return sum(widths) + 2 * (len(widths) - 1)


def metrics_table(label_headers, rows, nd=3, highlight=True):
    """rows = [(labels:list[str], metrics:dict)]. Highlights best per column.
    Transposes automatically if the table is wider than the terminal."""
    cols = []
    for _, m in rows:
        for k in m:
            if k not in cols:
                cols.append(k)
    styled = [[] for _ in rows]
    for col in cols:
        vals = [m.get(col) for _, m in rows]
        nums = [v for v in vals if is_num(v) and not is_nan(v)]
        can_hl = highlight and len(rows) > 1 and len(set(nums)) > 1 and not count_like(col)
        best = (min if lower_better(col) else max)(nums) if can_hl else None
        for i, v in enumerate(vals):
            s = fmt(v, nd)
            if can_hl and is_num(v) and v == best:
                s = bold(green(s))
            styled[i].append(s)

    headers = list(label_headers) + cols
    body = [list(map(str, labels)) + styled[i] for i, (labels, _) in enumerate(rows)]
    n_lab = len(label_headers)
    aligns = ["<"] * n_lab + [">"] * len(cols)

    if grid_width(headers, body) > term_width() and len(body) <= len(cols):
        # transpose: one row per metric, one column per original row
        t_headers = ["metric"] + [" / ".join(r[:n_lab]) or f"row{i}" for i, r in enumerate(body)]
        t_rows = [[col] + [body[i][n_lab + j] for i in range(len(body))] for j, col in enumerate(cols)]
        print_grid(t_headers, t_rows, ["<"] + [">"] * len(body))
    else:
        print_grid(headers, body, aligns)
    if highlight and len(rows) > 1:
        print(dim("  green = best in column (lower is better for loss/error-type metrics)"))


# --------------------------------------------------------- summary collector
SUMMARY = []  # dicts: file, tag, labels(str), metrics(dict)


def remember(file, tag, labels, metrics):
    SUMMARY.append({"file": os.path.basename(file), "tag": tag,
                    "label": " / ".join(labels), "metrics": metrics})


# --------------------------------------------------------------------- CSV
def read_table_file(path):
    delim = "\t" if path.lower().endswith(".tsv") else ","
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh, delimiter=delim))


def to_number(s):
    if s is None:
        return None
    s = s.strip()
    if s == "":
        return None
    if re.fullmatch(r"[+-]?\d+", s):
        return int(s)
    try:
        return float(s)
    except ValueError:
        raise


def print_csv(path, args):
    rows = read_table_file(path)
    banner(f"{path}")
    if not rows:
        print("  (empty file)")
        return
    cols = list(rows[0].keys())

    numeric, labels = [], []
    for col in cols:
        try:
            for r in rows:
                to_number(r[col])
            if all((r[col] or "").strip() == "" for r in rows):
                raise ValueError
            numeric.append(col)
        except (ValueError, TypeError):
            labels.append(col)

    group = args.group_by if args.group_by else ("m" if "m" in numeric else None)
    if group and group not in cols:
        print(yellow(f"  --group-by column '{group}' not found; ignoring"))
        group = None
    if group in numeric:
        numeric.remove(group)
    if group in labels:
        labels.remove(group)

    if args.sort and args.sort not in cols:
        print(yellow(f"  --sort column '{args.sort}' not found; ignoring"))
        args.sort = None

    def build(group_rows):
        out = []
        for r in group_rows:
            lab = [r[l] for l in labels]
            met = OrderedDict((k, to_number(r[k])) for k in numeric)
            out.append((lab, met, r))
        if args.sort:
            key = args.sort
            def sk(t):
                v = t[2][key]
                try:
                    v = to_number(v)
                except ValueError:
                    pass
                return (v is None, v if v is not None else 0)
            out.sort(key=sk, reverse=not lower_better(key) and key in numeric)
        return [(a, b) for a, b, _ in out]

    groups = OrderedDict()
    if group:
        for r in rows:
            groups.setdefault(r[group], []).append(r)
    else:
        groups[None] = rows

    for g, grows in groups.items():
        section(f"{group} = {g}" if group else f"{len(grows)} rows")
        built = build(grows)
        metrics_table(labels if labels else ["#"], built if labels else
                      [([str(i)], m) for i, (_, m) in enumerate(built)], args.decimals)
        for lab, met in built:
            remember(path, f"{group}={g}" if group else "", lab, met)

    # mean across groups, per label combination
    if group and len(groups) > 1 and numeric:
        section(f"Mean across {group} values")
        agg = OrderedDict()
        for r in rows:
            agg.setdefault(tuple(r[l] for l in labels), []).append(r)
        mean_cols = [k for k in numeric if not count_like(k)]
        out = []
        for key, rs in agg.items():
            met = OrderedDict()
            for k in mean_cols:
                vals = [to_number(x[k]) for x in rs if to_number(x[k]) is not None]
                met[k] = sum(vals) / len(vals) if vals else None
            out.append((list(key), met))
        metrics_table(labels if labels else ["#"], out if labels else
                      [([str(i)], m) for i, (_, m) in enumerate(out)], args.decimals)


# -------------------------------------------------------------------- JSON
HEX = re.compile(r"^[0-9a-fA-F]{40,}$")


def fmt_scalar(v, nd):
    if isinstance(v, str):
        if HEX.match(v):
            return v[:12] + "..."
        return v if len(v) <= 110 else v[:107] + "..."
    return fmt(v, nd)


def render_tree(obj, nd, indent=2):
    pad_s = " " * indent
    if isinstance(obj, dict):
        kw = min(max((len(str(k)) for k in obj), default=0), 40)
        for k, v in obj.items():
            if isinstance(v, dict):
                print(f"{pad_s}{bold(str(k))}:")
                render_tree(v, nd, indent + 4)
            elif isinstance(v, list):
                if all(not isinstance(x, (dict, list)) for x in v):
                    print(f"{pad_s}{pad(k, kw)}  [{', '.join(fmt_scalar(x, nd) for x in v)}]")
                else:
                    print(f"{pad_s}{bold(str(k))}:")
                    render_tree(v, nd, indent + 4)
            else:
                print(f"{pad_s}{pad(k, kw)}  {fmt_scalar(v, nd)}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, (dict, list)):
                print(f"{pad_s}[{i}]")
                render_tree(v, nd, indent + 4)
            else:
                print(f"{pad_s}- {fmt_scalar(v, nd)}")
    else:
        print(f"{pad_s}{fmt_scalar(obj, nd)}")


def numeric_grid(v):
    """dict of dict of numbers (confusion-matrix shaped)?"""
    return (isinstance(v, dict) and v and
            all(isinstance(r, dict) and r and all(is_num(x) for x in r.values()) for r in v.values()))


def is_ci_entry(v):
    if not isinstance(v, dict):
        return None
    ci = None
    for k, x in v.items():
        if isinstance(x, list) and len(x) == 2 and all(is_num(y) for y in x):
            ci = k
            break
    if ci is None:
        return None
    mean = next((k for k, x in v.items() if is_num(x) and ("diff" in k.lower() or "mean" in k.lower())), None)
    if mean is None:
        mean = next((k for k, x in v.items() if is_num(x)), None)
    return (mean, ci) if mean else None


def is_ci_dict(v):
    return isinstance(v, dict) and v and all(is_ci_entry(x) for x in v.values())


def is_model_dict(v):
    return (isinstance(v, dict) and v and all(isinstance(x, dict) for x in v.values())
            and any(is_num(y) or (isinstance(y, dict) and y and all(is_num(z) for z in y.values()))
                    for x in v.values() for y in x.values())
            and not is_ci_dict(v))


def ordered_labels(labels):
    labels = list(labels)
    if set(labels) <= {"H", "D", "A"}:
        return [l for l in ("H", "D", "A") if l in labels]
    return labels


def print_confusion(name, grid, title_extra=""):
    row_labels = list(grid.keys())
    col_labels = []
    for r in grid.values():
        for k in r:
            if k not in col_labels:
                col_labels.append(k)
    all_labels = ordered_labels(list(OrderedDict.fromkeys(row_labels + col_labels)))
    rl = [l for l in all_labels if l in row_labels] + [l for l in row_labels if l not in all_labels]
    cl = all_labels
    print(bold(f"\n  {name}") + dim(f"  (rows = actual, cols = predicted){title_extra}"))
    headers = [""] + [f"pred {l}" for l in cl] + ["total"]
    out = []
    for a in rl:
        cells = [grid[a].get(p, 0) for p in cl]
        styled = [bold(green(fmt(v))) if p == a else fmt(v) for p, v in zip(cl, cells)]
        out.append([f"actual {a}"] + styled + [fmt(sum(cells))])
    print_grid(headers, out, ["<"] + [">"] * (len(cl) + 1))


def render_model_dict(path, title, d, args):
    section(title)
    rows, counts, confs = [], OrderedDict(), OrderedDict()
    has_desc = any(isinstance(x.get("description"), str) for x in d.values())
    for name, v in d.items():
        met = OrderedDict()
        for k, x in v.items():
            if is_num(x):
                met[k] = x
            elif isinstance(x, dict) and x:
                if numeric_grid(x):
                    confs.setdefault(k, OrderedDict())[name] = x
                elif all(is_num(z) for z in x.values()):
                    if "count" in k.lower():
                        counts.setdefault(k, OrderedDict())[name] = x
                    else:
                        for sk, sv in x.items():
                            met[f"{k}_{sk}"] = sv
        labels = [name] + ([str(v.get("description", ""))] if has_desc else [])
        rows.append((labels, met))
        remember(path, title, [name], met)
    metrics_table(["model"] + (["description"] if has_desc else []), rows, args.decimals)

    for ck, per_model in counts.items():
        print(bold(f"\n  {ck}"))
        subs = []
        for x in per_model.values():
            for k in x:
                if k not in subs:
                    subs.append(k)
        subs = ordered_labels(subs)
        out = []
        for name, x in per_model.items():
            tot = sum(x.values()) or 1
            out.append([name] + [f"{fmt(x.get(s, 0))} ({x.get(s, 0) / tot:.0%})" for s in subs])
        print_grid(["model"] + subs, out, ["<"] + [">"] * len(subs))

    for ck, per_model in confs.items():
        print(bold(cyan(f"\n  {ck}")))
        for name, grid in per_model.items():
            print_confusion(name, grid)


def render_ci_dict(title, d, args):
    section(title)
    lb = lower_better(title)
    out = []
    for name, v in d.items():
        mk, ck = is_ci_entry(v)
        lo, hi = v[ck]
        mean = v[mk]
        if lo > 0 or hi < 0:
            if lb or "diff" in mk.lower():
                verdict = green("negative: first lower") if mean < 0 else red("positive: first higher")
                if not lb:
                    verdict = yellow("excludes 0 (" + ("-" if mean < 0 else "+") + ")")
                elif mean < 0:
                    verdict = green("first better (lower)")
                else:
                    verdict = red("first worse (higher)")
            else:
                verdict = yellow("excludes 0")
        else:
            verdict = dim("CI includes 0")
        extra = "  ".join(f"{k}={fmt(x, 3)}" for k, x in v.items() if k not in (mk, ck) and is_num(x))
        out.append([name, fmt(mean, 4), f"[{lo:+.4f}, {hi:+.4f}]", verdict])
    print_grid(["comparison", mk, ck, "verdict"], out, ["<", ">", ">", "<"])
    if lb:
        print(dim("  loss-type metric: negative mean difference = first model is better."))


def render_node(path, title, v, args):
    if is_ci_dict(v):
        render_ci_dict(title, v, args)
    elif is_model_dict(v):
        render_model_dict(path, title, v, args)
    elif isinstance(v, dict) and v and all(isinstance(x, dict) for x in v.values()) \
            and all(any(isinstance(y, dict) for y in x.values()) for x in v.values()) \
            and not numeric_grid(v):
        for k, sub in v.items():
            render_node(path, f"{title} / {k}", sub, args)
    elif numeric_grid(v):
        section(title)
        print_confusion(title, v)
    elif isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
        render_records(title, v, args)
    else:
        section(title)
        render_tree(v, args.decimals)


def render_records(title, recs, args):
    section(f"{title}  ({len(recs)} records)")
    cols = []
    for r in recs:
        for k in r:
            if k not in cols:
                cols.append(k)
    rows = [[fmt_scalar(r.get(k), args.decimals) for k in cols] for r in recs]
    aligns = [">" if all(is_num(r.get(k)) or r.get(k) is None for r in recs) else "<" for k in cols]
    print_grid(cols, rows, aligns)


def print_json(path, args):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    banner(f"{path}")
    if isinstance(data, list):
        if data and all(isinstance(x, dict) for x in data):
            render_records("records", data, args)
        else:
            render_tree(data, args.decimals)
        return
    if not isinstance(data, dict):
        render_tree(data, args.decimals)
        return

    scalars = OrderedDict((k, v) for k, v in data.items() if not isinstance(v, (dict, list)))
    if scalars:
        section("Overview")
        render_tree(scalars, args.decimals)
    for k, v in data.items():
        if k in scalars:
            continue
        render_node(path, str(k), v, args)


# ------------------------------------------------------------------ summary
def print_summary(args):
    if not SUMMARY:
        return
    banner("SUMMARY ACROSS ALL FILES")
    pref = ["accuracy", "macro_f1", "log_loss"]
    present = []
    for s in SUMMARY:
        for k in s["metrics"]:
            if k not in present:
                present.append(k)
    cols = [k for k in pref if k in present] or [k for k in present if not count_like(k)][:6]
    rows = [([s["file"], s["tag"], s["label"]],
             OrderedDict((k, s["metrics"].get(k)) for k in cols)) for s in SUMMARY]
    # drop empty tag column if unused
    if not any(s["tag"] for s in SUMMARY):
        rows = [([l[0], l[2]], m) for l, m in rows]
        metrics_table(["file", "model"], rows, args.decimals)
    else:
        metrics_table(["file", "group", "model"], rows, args.decimals)


# --------------------------------------------------------------------- main
EXTS = (".csv", ".tsv", ".json")


def collect(paths):
    found = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for fn in sorted(files):
                    if fn.lower().endswith(EXTS):
                        found.append(os.path.join(root, fn))
        elif any(ch in p for ch in "*?["):
            found += [x for x in sorted(glob.glob(p, recursive=True)) if os.path.isfile(x)]
        elif os.path.isfile(p):
            found.append(p)
        else:
            print(yellow(f"warning: '{p}' not found"), file=sys.stderr)
    seen, out = set(), []
    for f_ in found:
        key = os.path.abspath(f_)
        if key not in seen:
            seen.add(key)
            out.append(f_)
    return out


def main():
    global USE_COLOR
    ap = argparse.ArgumentParser(
        description="Pretty-print CSV/TSV/JSON result files to the terminal.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("paths", nargs="+", help="files, directories (recursive) or glob patterns")
    ap.add_argument("--group-by", help="CSV column to split tables by (default: 'm' if present)")
    ap.add_argument("--sort", help="CSV column to sort rows by")
    ap.add_argument("--decimals", type=int, default=3, help="decimals for floats (default 3)")
    ap.add_argument("--summary", action="store_true", help="also print one combined table across all files")
    ap.add_argument("--no-color", action="store_true", help="disable ANSI colors")
    args = ap.parse_args()

    if args.no_color:
        USE_COLOR = False

    files = collect(args.paths)
    if not files:
        print("No .csv/.tsv/.json files found.", file=sys.stderr)
        sys.exit(1)

    for path in files:
        try:
            if path.lower().endswith(".json"):
                print_json(path, args)
            else:
                print_csv(path, args)
        except Exception as e:  # keep going so one bad file doesn't stop the rest
            print(red(f"\nerror reading {path}: {type(e).__name__}: {e}"), file=sys.stderr)

    if args.summary and len(files) > 1:
        print_summary(args)
    print()


if __name__ == "__main__":
    main()