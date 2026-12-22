"""
READ-ONLY recomputation of the VulGraphRAG evaluation statistics.

Safety:
  - Opens datasets.db with SQLite URI mode=ro (any write attempt raises an error).
  - No API calls, no network, no project imports.
  - Writes output ONLY to --out (must be outside the project folder).

Usage (from a folder OUTSIDE the project):
  python -I recompute_stats_readonly.py --db path/to/datasets.db --out path/to/output_dir

Pre-registered stopping rule:
  Step 1 recomputes the confusion matrices. If ANY count differs from the
  manuscript (Table 5 / Fig. 3), the script STOPS before computing any
  statistics and reports the mismatch.
"""
import argparse, json, math, os, random, sqlite3, sys, statistics as st

PAPER = {  # TP, FP, FN, TN as reported in the manuscript
    "no-RAG":         (262, 708, 1324, 12232),
    "Categorical":    (160, 685, 1426, 12255),
    "Keyword":        (763, 126, 823, 12814),
    "Routed Keyword": (783, 125, 803, 12815),
    "Vector":         (257, 284, 1329, 12656),
    "Hybrid":         (1068, 793, 518, 12147),
}
VERIFIER_TABLES = {
    "Categorical":    "eval_verifier_results_graph_v1",
    "Keyword":        "eval_verifier_results_graph_v2",
    "Routed Keyword": "eval_verifier_results_graph_v3",
    "Vector":         "eval_verifier_results_graph",      # V4 has no suffix
    "Hybrid":         "eval_verifier_results_graph_v5",
}
DETECTOR_TABLE = "eval_detector_results"
PAIRS = [("no-RAG", "Keyword"), ("Keyword", "Routed Keyword"), ("Routed Keyword", "Hybrid"),
         ("no-RAG", "Categorical"), ("no-RAG", "Vector"), ("Categorical", "Routed Keyword")]
B = 2000
SEED = 20261029


def cols(con, t):
    return [r[1] for r in con.execute(f'PRAGMA table_info("{t}")')]


def pick(cands, available, what, table):
    for c in cands:
        if c in available:
            return c
    sys.exit(f"STOP: no {what} column in {table}. Columns are: {available}")


def parse_label_from_raw(raw):
    """Fallback: read the label from the model's JSON answer inside raw_response."""
    try:
        d = json.loads(raw) if isinstance(raw, str) else raw
        if isinstance(d, str):
            d = json.loads(d)
        content = d["choices"][0]["message"]["content"]
        content = content.strip().strip("`").replace("json\n", "", 1)
        return int(json.loads(content)["label"])
    except Exception:
        return None


def usage_from_raw(raw):
    try:
        d = json.loads(raw) if isinstance(raw, str) else raw
        if isinstance(d, str):
            d = json.loads(d)
        u = d.get("usage") or {}
        return (u.get("prompt_tokens"), u.get("completion_tokens"),
                u.get("prompt_cache_hit_tokens"))
    except Exception:
        return (None, None, None)


def confusion(y, p):
    tp = sum(1 for a, b in zip(y, p) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(y, p) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y, p) if a == 1 and b == 0)
    tn = sum(1 for a, b in zip(y, p) if a == 0 and b == 0)
    return tp, fp, fn, tn


def metrics(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    kappa = (po - pe) / (1 - pe) if pe != 1 else 0.0
    bal = 0.5 * (rec + (tn / (tn + fp) if tn + fp else 0.0))
    return dict(acc=po, prec=prec, rec=rec, f1=f1, mcc=mcc, kappa=kappa, bal_acc=bal)


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value (binomial test on discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    logp = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)
            for i in range(0, k + 1)]
    m = max(logp)
    tail = math.exp(m) * sum(math.exp(x - m) for x in logp)
    return min(1.0, 2 * tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    db_abs = os.path.abspath(a.db)
    out_abs = os.path.abspath(a.out)
    proj = os.path.dirname(db_abs)
    if os.path.commonpath([proj, out_abs]) == proj:
        sys.exit(f"STOP: --out ({out_abs}) is inside the project folder. Choose a folder outside it.")
    os.makedirs(out_abs, exist_ok=True)

    uri = "file:" + db_abs.replace("\\", "/") + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.execute("PRAGMA query_only = ON")
    print(f"Opened READ-ONLY: {db_abs}")

    # ---------- discover columns ----------
    dcols = cols(con, DETECTOR_TABLE)
    d_id = pick(["sample_id", "id"], dcols, "id", DETECTOR_TABLE)
    d_gt = pick(["ground_truth", "target"], dcols, "ground truth", DETECTOR_TABLE)
    d_pred = next((c for c in ["detector_pred", "pred", "prediction", "predicted_label", "label"] if c in dcols), None)
    d_raw = "raw_response" if "raw_response" in dcols else None
    print(f"{DETECTOR_TABLE}: id={d_id}, gt={d_gt}, pred={d_pred or 'parsed from raw_response'}")

    det = {}
    q = f'SELECT "{d_id}", "{d_gt}", {f"{chr(34)}{d_pred}{chr(34)}" if d_pred else "NULL"}, {f"{chr(34)}{d_raw}{chr(34)}" if d_raw else "NULL"} FROM "{DETECTOR_TABLE}"'
    for sid, gt, pred, raw in con.execute(q):
        if pred is None and raw is not None:
            pred = parse_label_from_raw(raw)
        det[sid] = (int(gt), None if pred is None else int(pred), raw)

    ver = {}
    vmeta = {}
    for name, t in VERIFIER_TABLES.items():
        vc = cols(con, t)
        v_id = pick(["sample_id", "id"], vc, "id", t)
        v_pred = pick(["verifier_pred", "pred", "prediction"], vc, "prediction", t)
        v_raw = "raw_response" if "raw_response" in vc else None
        v_lat = "latency_ms" if "latency_ms" in vc else None
        rows = {}
        meta = {}
        q = f'SELECT "{v_id}", "{v_pred}", {f"{chr(34)}{v_raw}{chr(34)}" if v_raw else "NULL"}, {f"{chr(34)}{v_lat}{chr(34)}" if v_lat else "NULL"} FROM "{t}" WHERE "{v_pred}" IS NOT NULL'
        for sid, pred, raw, lat in con.execute(q):
            rows[sid] = int(pred)
            meta[sid] = (raw, lat)
        ver[name] = rows
        vmeta[name] = meta
        print(f"{t}: {len(rows)} non-null predictions")

    common = set(det)
    for r in ver.values():
        common &= set(r)
    common = sorted(common)
    print(f"Common test set: {len(common)} functions (manuscript: 14,526)")

    y = [det[s][0] for s in common]
    preds = {"no-RAG": [det[s][1] for s in common]}
    if any(p is None for p in preds["no-RAG"]):
        sys.exit("STOP: some detector predictions could not be read; report the detector column names.")
    for name in VERIFIER_TABLES:
        preds[name] = [ver[name][s] for s in common]

    # ---------- STEP 1: pre-registered check against manuscript ----------
    print("\nSTEP 1 - confusion matrices vs manuscript")
    ok = True
    cm = {}
    for name in PAPER:
        cm[name] = confusion(y, preds[name])
        match = cm[name] == PAPER[name]
        ok &= match
        print(f"  {name:15s} recomputed TP/FP/FN/TN={cm[name]}  paper={PAPER[name]}  {'OK' if match else 'MISMATCH'}")
    if len(common) != 14526 or not ok:
        json.dump({"n_common": len(common), "recomputed": cm, "paper": PAPER},
                  open(os.path.join(out_abs, "STOPPED_mismatch.json"), "w"), indent=2)
        sys.exit("\nSTOP (pre-registered rule): counts do not match the manuscript. No statistics computed. Send this output back.")

    # ---------- STEP 2: point metrics + bootstrap CIs ----------
    print("\nSTEP 2 - metrics with 95% intervals (Wilson for acc/prec/rec; paired bootstrap B=2000 for F1/MCC)")
    rng = random.Random(SEED)
    n = len(common)
    idx_sets = [[rng.randrange(n) for _ in range(n)] for _ in range(B)]
    boot = {name: {"f1": [], "mcc": []} for name in PAPER}
    for idx in idx_sets:
        yy = [y[i] for i in idx]
        for name in PAPER:
            m = metrics(*confusion(yy, [preds[name][i] for i in idx]))
            boot[name]["f1"].append(m["f1"])
            boot[name]["mcc"].append(m["mcc"])

    def pct(v):
        s = sorted(v)
        return (s[int(0.025 * len(s))], s[int(0.975 * len(s)) - 1])

    results = {}
    for name in PAPER:
        tp, fp, fn, tn = cm[name]
        m = metrics(tp, fp, fn, tn)
        m["acc_ci"] = wilson(tp + tn, n)
        m["prec_ci"] = wilson(tp, tp + fp)
        m["rec_ci"] = wilson(tp, tp + fn)
        m["f1_ci"] = pct(boot[name]["f1"])
        m["mcc_ci"] = pct(boot[name]["mcc"])
        results[name] = m
        print(f"  {name:15s} F1={100*m['f1']:.2f} [{100*m['f1_ci'][0]:.2f}, {100*m['f1_ci'][1]:.2f}]  "
              f"MCC={m['mcc']:.3f} [{m['mcc_ci'][0]:.3f}, {m['mcc_ci'][1]:.3f}]  kappa={m['kappa']:.3f}  BalAcc={100*m['bal_acc']:.2f}")

    # ---------- STEP 3: paired comparisons ----------
    print("\nSTEP 3 - paired comparisons (McNemar exact on correctness; bootstrap CI of F1 difference)")
    pairs = {}
    for A, Bn in PAIRS:
        ca = [int(p == t) for p, t in zip(preds[A], y)]
        cb = [int(p == t) for p, t in zip(preds[Bn], y)]
        b = sum(1 for u, v in zip(ca, cb) if u == 1 and v == 0)
        c = sum(1 for u, v in zip(ca, cb) if u == 0 and v == 1)
        p = mcnemar_exact(b, c)
        diffs = [fb - fa for fa, fb in zip(boot[A]["f1"], boot[Bn]["f1"])]
        dci = pct(diffs)
        d = results[Bn]["f1"] - results[A]["f1"]
        pairs[f"{A} -> {Bn}"] = dict(only_A_correct=b, only_B_correct=c, mcnemar_p=p,
                                     delta_f1=d, delta_f1_ci=dci)
        print(f"  {A:15s} -> {Bn:15s} dF1={100*d:+.2f} [{100*dci[0]:+.2f}, {100*dci[1]:+.2f}]  "
              f"McNemar b={b} c={c} p={p:.2e}")

    # ---------- STEP 4: tokens and latency ----------
    print("\nSTEP 4 - logged tokens and latency (verifier/detector calls only; router/extraction calls are not logged)")
    cost = {}
    def summarise(name, items):
        pt = [u[0] for u, _ in items if u[0] is not None]
        ct = [u[1] for u, _ in items if u[1] is not None]
        ch = [u[2] for u, _ in items if u[2] is not None]
        lat = [l for _, l in items if l is not None]
        r = dict(n=len(items), prompt_tokens_mean=st.mean(pt) if pt else None,
                 completion_tokens_mean=st.mean(ct) if ct else None,
                 cache_hit_tokens_mean=st.mean(ch) if ch else None,
                 prompt_tokens_total=sum(pt), completion_tokens_total=sum(ct),
                 latency_ms_mean=st.mean(lat) if lat else None,
                 latency_ms_median=st.median(lat) if lat else None)
        cost[name] = r
        lm = f"{r['latency_ms_mean']/1000:.1f}s" if r["latency_ms_mean"] else "n/a"
        pm = f"{r['prompt_tokens_mean']:.0f}" if r["prompt_tokens_mean"] else "n/a"
        cm_ = f"{r['completion_tokens_mean']:.0f}" if r["completion_tokens_mean"] else "n/a"
        print(f"  {name:20s} mean prompt={pm}  completion={cm_}  mean latency={lm}")
    summarise("Classifier (all)", [(usage_from_raw(det[s][2]), None) for s in common])
    for name in VERIFIER_TABLES:
        summarise(f"Reasoner {name}", [(usage_from_raw(vmeta[name][s][0]), vmeta[name][s][1]) for s in common])

    json.dump({"n_common": n, "bootstrap_B": B, "seed": SEED, "confusion": cm,
               "metrics": results, "paired": pairs, "cost": cost},
              open(os.path.join(out_abs, "vulgraphrag_stats.json"), "w"), indent=2)
    print(f"\nDone. Results written to {os.path.join(out_abs, 'vulgraphrag_stats.json')}. Nothing in the project or database was modified.")


if __name__ == "__main__":
    main()
