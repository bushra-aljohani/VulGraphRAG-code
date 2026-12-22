"""
Cross-version accuracy comparison: Detector vs BM25 vs Graph v1–v5
Run: python scripts/compare_all_versions.py
"""
import sqlite3
from pathlib import Path

DB = Path(__file__).resolve().parents[1] / "datasets.db"

# ------------------------------------------------------------------
# Step 1 — Show v5 run breakdown
# ------------------------------------------------------------------
conn = sqlite3.connect(DB)

print("=== v5 run breakdown ===")
rows = conn.execute("""
    SELECT run_id,
           COUNT(*)                                                        AS total_rows,
           SUM(CASE WHEN verifier_pred IS NOT NULL THEN 1 ELSE 0 END)     AS ok,
           SUM(CASE WHEN error        IS NOT NULL THEN 1 ELSE 0 END)      AS err
    FROM eval_verifier_results_graph_v5
    GROUP BY run_id
    ORDER BY MIN(created_at)
""").fetchall()
for r in rows:
    print(f"  run_id={r[0]}  total={r[1]}  ok={r[2]}  err={r[3]}")

# ------------------------------------------------------------------
# Step 2 — Full cross-version comparison
# For v5 with duplicate rows (error then retry), MAX(verifier_pred)
# picks the successful prediction over a NULL error row.
# ------------------------------------------------------------------
sql = """
WITH v5_best AS (
    -- One row per sample_id: prefer non-null verifier_pred
    SELECT sample_id,
           MAX(verifier_pred) AS verifier_pred   -- NULL < 0 < 1
    FROM eval_verifier_results_graph_v5
    WHERE retrieval_method = 'graph_hybrid_v5_llm_router_fulltext_vector_rrf'
    GROUP BY sample_id
),
base_samples AS (
    -- Restrict to sample_ids that have a valid v5 prediction
    SELECT d.sample_id, d.ground_truth
    FROM eval_detector_results d
    JOIN v5_best v5 ON v5.sample_id = d.sample_id
    WHERE d.ground_truth IN (0, 1)
      AND v5.verifier_pred IS NOT NULL
),
scores AS (
    SELECT 'Detector'                   AS method, b.ground_truth, d.detector_pred  AS pred
    FROM base_samples b JOIN eval_detector_results          d   ON d.sample_id   = b.sample_id
    UNION ALL
    SELECT 'BM25 Verifier',                               b.ground_truth, v.verifier_pred
    FROM base_samples b JOIN eval_verifier_results          v   ON v.sample_id   = b.sample_id
    UNION ALL
    SELECT 'Graph v1 (CWE routed)',                       b.ground_truth, v1.verifier_pred
    FROM base_samples b JOIN eval_verifier_results_graph_v1 v1  ON v1.sample_id  = b.sample_id
    UNION ALL
    SELECT 'Graph v2 (fulltext)',                          b.ground_truth, v2.verifier_pred
    FROM base_samples b JOIN eval_verifier_results_graph_v2 v2  ON v2.sample_id  = b.sample_id
    UNION ALL
    SELECT 'Graph v3 (routed BM25)',                      b.ground_truth, v3.verifier_pred
    FROM base_samples b JOIN eval_verifier_results_graph_v3 v3  ON v3.sample_id  = b.sample_id
    UNION ALL
    SELECT 'Graph v4 (vector)',                            b.ground_truth, g.verifier_pred
    FROM base_samples b JOIN eval_verifier_results_graph   g    ON g.sample_id   = b.sample_id
    WHERE g.retrieval_method = 'graph_vector_v4'
    UNION ALL
    SELECT 'Graph v5 (hybrid+LLM router)',                 b.ground_truth, v5.verifier_pred
    FROM base_samples b JOIN v5_best v5                         ON v5.sample_id  = b.sample_id
),
confusion AS (
    SELECT method,
        SUM(CASE WHEN pred=1 AND ground_truth=1 THEN 1 ELSE 0 END) AS TP,
        SUM(CASE WHEN pred=1 AND ground_truth=0 THEN 1 ELSE 0 END) AS FP,
        SUM(CASE WHEN pred=0 AND ground_truth=1 THEN 1 ELSE 0 END) AS FN,
        SUM(CASE WHEN pred=0 AND ground_truth=0 THEN 1 ELSE 0 END) AS TN,
        COUNT(*) AS n
    FROM scores
    WHERE pred IN (0, 1)
    GROUP BY method
)
SELECT
    method,
    TP, FP, FN, TN, n,
    ROUND(1.0*(TP+TN) / NULLIF(n, 0),              4) AS accuracy,
    ROUND(1.0*TP      / NULLIF(TP+FP, 0),           4) AS precision,
    ROUND(1.0*TP      / NULLIF(TP+FN, 0),           4) AS recall,
    ROUND(2.0*TP      / NULLIF(2*TP+FP+FN, 0),      4) AS f1
FROM confusion
ORDER BY f1 DESC;
"""

print("\n=== Cross-version comparison ===")
print(f"{'Method':<35} {'n':>6} {'TP':>6} {'FP':>6} {'FN':>6} {'TN':>6} "
      f"{'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7}")
print("-" * 100)

results = conn.execute(sql).fetchall()
for r in results:
    method, TP, FP, FN, TN, n, acc, prec, rec, f1 = r
    print(f"{method:<35} {n:>6} {TP:>6} {FP:>6} {FN:>6} {TN:>6} "
          f"{acc:>7.4f} {prec:>7.4f} {rec:>7.4f} {f1:>7.4f}")

conn.close()
