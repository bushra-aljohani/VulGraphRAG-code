"""
Retrieval Metrics for VulGraphRAG (Paper 2)
============================================
Computes IR retrieval metrics using the ranx library for all five
graph-based retrieval configurations.

Metrics: Precision@K, Recall@K, HitRate@K, MRR@K, NDCG@K, MAP@K

Relevance definition (graded), per query:
  - Vulnerable query (ground_truth=1):
      2 = retrieved is vulnerable AND same CWE  (exact match)
      1 = retrieved is vulnerable but different CWE  (partial)
      0 = retrieved is safe  (not relevant)
  - Safe query (ground_truth=0):
      1 = retrieved is safe  (relevant)
      0 = retrieved is vulnerable  (not relevant)

Note: this evaluates relevance *within the retrieved set* (top-K)
rather than against an exhaustive corpus-wide relevance labeling.
"""

import argparse
import json
import logging
import sqlite3
from pathlib import Path

from ranx import Qrels, Run, evaluate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("retrieval-metrics")

DB_PATH = Path(__file__).resolve().parents[1] / "datasets.db"

# Map of friendly name -> verifier-results table
METHODS = {
    "Categorical Retrieval":    "eval_verifier_results_graph_v1",
    "Keyword Retrieval":        "eval_verifier_results_graph_v2",
    "Routed Keyword Retrieval": "eval_verifier_results_graph_v3",
    "Vector Retrieval":         "eval_verifier_results_graph",     # v4
    "Hybrid Retrieval":         "eval_verifier_results_graph_v5",
}


def load_common_set(conn):
    """Return the set of sample_ids that all five graph methods scored."""
    log.info("Loading common test set (samples scored by all 5 methods) ...")
    rows = conn.execute(
        """
        SELECT v1.sample_id
        FROM eval_verifier_results_graph_v1 v1
        JOIN eval_verifier_results_graph_v2 v2 ON v1.sample_id = v2.sample_id
        JOIN eval_verifier_results_graph_v3 v3 ON v1.sample_id = v3.sample_id
        JOIN eval_verifier_results_graph    v4 ON v1.sample_id = v4.sample_id
        JOIN eval_verifier_results_graph_v5 v5 ON v1.sample_id = v5.sample_id
        WHERE v1.verifier_pred IS NOT NULL
          AND v2.verifier_pred IS NOT NULL
          AND v3.verifier_pred IS NOT NULL
          AND v4.verifier_pred IS NOT NULL
          AND v5.verifier_pred IS NOT NULL
        """
    ).fetchall()
    ids = {r[0] for r in rows}
    log.info("  %d samples in common set", len(ids))
    return ids


def load_rag_index(conn):
    """Load CWE and vulnerability status for every sample in the corpus."""
    log.info("Loading RAG index metadata ...")
    rows = conn.execute(
        "SELECT id, is_vulnerable, cwe FROM rag_index_final"
    ).fetchall()
    index = {}
    for row_id, is_vuln, cwe in rows:
        index[row_id] = {"is_vulnerable": bool(is_vuln), "cwe": cwe or "unknown"}
    log.info("  %d entries loaded", len(index))
    return index


def load_eval_data(conn, table_name, common_set):
    """Load retrieval results restricted to the common set."""
    log.info("Loading eval data from %s ...", table_name)
    rows = conn.execute(
        f"""
        SELECT d.sample_id, d.ground_truth, d.cwe, v.retrieved_ids, v.retrieval_scores
        FROM eval_detector_results d
        JOIN {table_name} v ON d.sample_id = v.sample_id
        WHERE v.verifier_pred IS NOT NULL
          AND v.retrieved_ids IS NOT NULL
          AND v.retrieved_ids != '[]'
        """
    ).fetchall()
    # Restrict to common set
    rows = [r for r in rows if r[0] in common_set]
    log.info("  %d samples with retrieval data (intersected with common set)", len(rows))
    return rows


def normalize_cwe(cwe_str):
    """Normalize ground-truth CWE: '['CWE-787']' -> 'CWE-787'."""
    if not cwe_str:
        return "unknown"
    s = cwe_str.strip()
    if s.startswith("['") and s.endswith("']"):
        return s[2:-2]
    return s


def compute_relevance(query_truth, query_cwe, retrieved_meta):
    if query_truth == 1:
        if retrieved_meta["is_vulnerable"]:
            return 2 if retrieved_meta["cwe"] == query_cwe else 1
        return 0
    else:
        return 1 if not retrieved_meta["is_vulnerable"] else 0


def build_qrels_and_run(eval_rows, rag_index, top_k):
    qrels_dict, run_dict, skipped = {}, {}, 0
    for sample_id, ground_truth, query_cwe_raw, retrieved_ids_json, scores_json in eval_rows:
        try:
            retrieved_ids = json.loads(retrieved_ids_json)
            scores = json.loads(scores_json) if scores_json else []
        except (json.JSONDecodeError, TypeError):
            skipped += 1; continue
        if not retrieved_ids:
            skipped += 1; continue

        retrieved_ids = retrieved_ids[:top_k]
        while len(scores) < len(retrieved_ids):
            scores.append(0.0)
        scores = scores[:top_k]
        query_cwe = normalize_cwe(query_cwe_raw)

        q_id = str(sample_id)
        qrels_dict[q_id] = {}
        run_dict[q_id]   = {}

        for i, rid in enumerate(retrieved_ids):
            d_id = str(rid)
            if rid in rag_index:
                rel = compute_relevance(ground_truth, query_cwe, rag_index[rid])
                qrels_dict[q_id][d_id] = int(rel)
            else:
                qrels_dict[q_id][d_id] = 0
            run_dict[q_id][d_id] = float(scores[i]) if scores[i] else float(top_k - i)

    log.info("  Built qrels/run: %d queries, %d skipped", len(qrels_dict), skipped)
    return Qrels(qrels_dict), Run(run_dict)


def evaluate_method(eval_rows, rag_index, top_k):
    splits = {
        "all":        eval_rows,
        "vulnerable": [r for r in eval_rows if r[1] == 1],
        "safe":       [r for r in eval_rows if r[1] == 0],
    }
    metrics = [f"precision@{top_k}", f"recall@{top_k}", f"hit_rate@{top_k}",
               f"mrr@{top_k}", f"ndcg@{top_k}", f"map@{top_k}"]
    out = {}
    for split_name, rows in splits.items():
        qrels, run = build_qrels_and_run(rows, rag_index, top_k)
        scores = evaluate(qrels, run, metrics)
        out[split_name] = {"n": len(qrels), **{m: round(scores[m], 4) for m in metrics}}
    return out


def print_method(name, results, top_k):
    metrics = [f"precision@{top_k}", f"recall@{top_k}", f"hit_rate@{top_k}",
               f"mrr@{top_k}", f"ndcg@{top_k}", f"map@{top_k}"]
    print(f"\n{'='*70}\n  {name}  (K={top_k})\n{'='*70}")
    for split in ["all", "vulnerable", "safe"]:
        r = results[split]
        print(f"\n  {split.upper()} (n={r['n']}):")
        for m in metrics:
            print(f"    {m.upper():<18}: {r[m]:.4f}  ({r[m]*100:.2f}%)")


def print_summary_table(all_results, top_k):
    """All five methods side-by-side on the ALL split."""
    metrics = [f"precision@{top_k}", f"recall@{top_k}", f"hit_rate@{top_k}",
               f"mrr@{top_k}", f"ndcg@{top_k}", f"map@{top_k}"]
    print(f"\n{'='*100}\n  SUMMARY — ALL QUERIES (K={top_k})\n{'='*100}")
    header = f"  {'Metric':<14}" + "".join(f" {name[:18]:>20}" for name in all_results.keys())
    print(header)
    print("  " + "-" * (len(header)-2))
    for m in metrics:
        row = f"  {m.upper():<14}"
        for name in all_results.keys():
            row += f" {all_results[name]['all'][m]:>20.4f}"
        print(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default=str(DB_PATH))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out", default="retrieval_metrics_results.json")
    args = parser.parse_args()

    conn = sqlite3.connect(args.db_path)
    common_set = load_common_set(conn)
    rag_index  = load_rag_index(conn)

    all_results = {}
    for friendly_name, table_name in METHODS.items():
        try:
            eval_rows = load_eval_data(conn, table_name, common_set)
            res = evaluate_method(eval_rows, rag_index, args.top_k)
            all_results[friendly_name] = res
            print_method(friendly_name, res, args.top_k)
        except Exception as e:
            log.error("Failed for %s: %s", friendly_name, e)

    print_summary_table(all_results, args.top_k)

    with open(args.out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {args.out}")

    conn.close()


if __name__ == "__main__":
    main()