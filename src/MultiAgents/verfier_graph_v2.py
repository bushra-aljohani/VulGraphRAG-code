"""
Graph RAG Verifier Agent v2 — MAF-V
=====================================
Uses Neo4j full-text search (keyword matching on code) + graph traversal
(CWE/CVE/severity enrichment) for retrieval.

v1 problem: CWE-only retrieval returned the same irrelevant samples for
            every query. No code similarity signal.
v2 fix:     Full-text search on code text (like BM25) + graph metadata
            enrichment (CWE family, CVE severity, attack vector).

Writes to: eval_verifier_results_graph (overwrites v1 — v1 backed up)

Prerequisites:
    Neo4j full-text index must exist:
    CREATE FULLTEXT INDEX sample_code_fulltext IF NOT EXISTS
    FOR (s:Sample) ON EACH [s.code]

Usage:
    python verifier_graph_v2.py --limit 20               # test
    python verifier_graph_v2.py                           # full run
    python verifier_graph_v2.py --concurrency 20          # parallel
    python verifier_graph_v2.py --retry-errors            # reprocess errors
"""

import argparse
import asyncio
import json
import logging
import os
import re
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase
from openai import AsyncOpenAI

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_ID     = "deepseek-chat"
DEEPSEEK_URL = "https://api.deepseek.com"
DB_PATH      = Path(__file__).resolve().parents[2] / "datasets.db"
NEO4J_URI    = "bolt://localhost:7687"
NEO4J_USER   = "neo4j"
NEO4J_PASS   = os.getenv("NEO4J_PASSWORD")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("verifier-graph-v2")


# ── System prompt (same as BM25 verifier) ─────────────────────────────────────
SYSTEM_PROMPT = """\
You are a security code analysis expert performing second-opinion verification.
You will receive: (1) the baseline detector's prediction, (2) retrieved similar
examples from a real CVE/CWE vulnerability database, and (3) the code to verify.

Respond ONLY with a valid JSON object — no markdown fences, no extra text:
{
  "label": <0 or 1>,
  "confidence": <float 0.0-1.0>,
  "reasoning": "<step-by-step chain-of-thought analysis, citing specific retrieved examples>",
  "cwe_detected": "<CWE-XXX or null>",
  "override": <true or false>,
  "key_evidence": "<the specific code line or pattern that determined your verdict>"
}
label=1 means vulnerable, label=0 means safe.
override=true if your verdict differs from the baseline detector's prediction.\
"""

# ── Pattern extraction prompt (v2: extracts code patterns, NOT CWE labels) ────
EXTRACT_PROMPT = """\
Analyze this code and extract:
1. The programming language (one of: C/C++, Java, Python, JavaScript, C#)
2. List the key function calls, API names, and security-relevant patterns.
   Focus on: memory operations, string handling, input parsing, file I/O,
   network calls, authentication, SQL queries, command execution.

Respond ONLY with a valid JSON object:
{
  "language": "<language>",
  "key_patterns": ["strcpy", "malloc", "free", "sprintf", ...],
  "search_query": "<a short search string combining the most distinctive function names and patterns>"
}

Code:
<code>
%s
</code>
"""


# ── CoT prompt builder ────────────────────────────────────────────────────────
def _build_prompt(code: str, detector_pred: int, detector_conf: float, rag: dict) -> str:
    det_label = "VULNERABLE (1)" if detector_pred == 1 else "SAFE (0)"
    examples_block = ""
    for i, ex in enumerate(rag["examples"], 1):
        vuln_tag = "VULNERABLE" if ex["is_vulnerable"] else "SAFE"
        severity = f" | Severity: {ex.get('cvss_severity', 'N/A')}" if ex.get("cvss_severity") else ""
        attack   = f" | Attack: {ex.get('attack_vector', 'N/A')}" if ex.get("attack_vector") else ""
        cve      = f" | CVE: {ex.get('cve_id', 'N/A')}" if ex.get("cve_id") else ""
        examples_block += (
            f"\n--- Example {i} [{vuln_tag}] | CWE: {ex['cwe']}"
            f"{severity}{attack}{cve}"
            f" | Relevance: {ex.get('score', 0):.2f} ---\n"
            f"{ex['code'][:600]}\n"
        )
    return f"""\
=== BASELINE DETECTOR PREDICTION ===
Prediction : {det_label}
Confidence : {detector_conf:.4f}
Note       : Zero-shot binary classifier (no vulnerability knowledge base context).

=== RETRIEVED SIMILAR CASES (method: {rag["retrieval_method"]} · language: {rag["retrieval_language"]}) ===
{examples_block}
=== CODE TO VERIFY ===
<code>
{code[:5000]}
</code>

=== VERIFICATION INSTRUCTIONS ===
1. Study the retrieved examples above — they are the most syntactically similar
   cases from a knowledge graph containing 524K real vulnerability samples,
   enriched with CVE severity scores and CWE classifications.
2. Does the query code share the vulnerability pattern of any VULNERABLE example?
3. Does it more closely match the structure of any SAFE example?
4. Determine whether the baseline detector's prediction ({det_label}) is correct.
5. If vulnerable, identify the specific CWE category.

Think step by step. Cite which retrieved example(s) most support your verdict.
Respond with ONLY the JSON object described in your system prompt.\
"""


# ── Graph Retriever v2 ────────────────────────────────────────────────────────
class GraphRetrieverV2:
    """
    v2: Full-text code search + graph metadata enrichment.
    Uses Neo4j's built-in full-text index for keyword matching (like BM25),
    then traverses graph edges to add CWE/CVE/severity context.
    """

    def __init__(self, neo4j_uri, neo4j_user, neo4j_pass, deepseek_key, top_k=5):
        self.driver        = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_pass))
        self.top_k         = top_k
        self.async_client  = AsyncOpenAI(api_key=deepseek_key, base_url=DEEPSEEK_URL)

        # Verify full-text index exists
        self._verify_index()
        log.info("Graph retriever v2 ready (full-text + graph enrichment)")

    def _verify_index(self):
        with self.driver.session() as session:
            result = session.run(
                "SHOW INDEXES YIELD name, state "
                "WHERE name = 'sample_code_fulltext' "
                "RETURN name, state"
            ).data()
            if not result:
                raise RuntimeError(
                    "Full-text index 'sample_code_fulltext' not found. "
                    "Run in Neo4j browser:\n"
                    "CREATE FULLTEXT INDEX sample_code_fulltext IF NOT EXISTS "
                    "FOR (s:Sample) ON EACH [s.code]"
                )
            state = result[0]["state"]
            if state != "ONLINE":
                raise RuntimeError(f"Full-text index state is '{state}', not ONLINE. Wait for it to build.")
            log.info("  Full-text index: ONLINE")

    def close(self):
        self.driver.close()

    def _fulltext_query(self, search_query: str, language: str, top_k: int) -> list:
        """
        Full-text search on code + graph enrichment.
        Hard language filter (like BM25 router) + graph metadata enrichment.
        Falls back to all-language search if not enough results.
        """
        # Escape special Lucene characters
        escaped = re.sub(r'([+\-&|!(){}[\]^"~*?:\\/])', r'\\\1', search_query)

        with self.driver.session() as session:
            # Step 1: Search within the correct language ONLY (hard filter)
            results = session.run(
                """
                CALL db.index.fulltext.queryNodes("sample_code_fulltext", $query)
                YIELD node AS s, score

                MATCH (s)-[:WRITTEN_IN]->(l:Language {name: $language})

                OPTIONAL MATCH (s)-[:HAS_CWE]->(c:CWE)
                OPTIONAL MATCH (s)-[:HAS_CVE]->(v:CVE)
                OPTIONAL MATCH (s)-[:HAS_ATTACK_VECTOR]->(a:AttackVector)

                RETURN s.id AS id, s.code AS code, s.is_vulnerable AS is_vulnerable,
                       c.id AS cwe, l.name AS language,
                       v.cvss_score AS cvss_score, v.cvss_severity AS cvss_severity,
                       v.id AS cve_id, a.name AS attack_vector,
                       score
                ORDER BY score DESC
                LIMIT $limit
                """,
                {"query": escaped, "language": language, "limit": top_k}
            ).data()

            # Step 2: Fallback — if not enough results, search all languages
            if len(results) < top_k:
                remaining = top_k - len(results)
                existing_ids = [r["id"] for r in results]
                more = session.run(
                    """
                    CALL db.index.fulltext.queryNodes("sample_code_fulltext", $query)
                    YIELD node AS s, score

                    WHERE NOT s.id IN $exclude

                    OPTIONAL MATCH (s)-[:WRITTEN_IN]->(l:Language)
                    OPTIONAL MATCH (s)-[:HAS_CWE]->(c:CWE)
                    OPTIONAL MATCH (s)-[:HAS_CVE]->(v:CVE)
                    OPTIONAL MATCH (s)-[:HAS_ATTACK_VECTOR]->(a:AttackVector)

                    RETURN s.id AS id, s.code AS code, s.is_vulnerable AS is_vulnerable,
                           c.id AS cwe, l.name AS language,
                           v.cvss_score AS cvss_score, v.cvss_severity AS cvss_severity,
                           v.id AS cve_id, a.name AS attack_vector,
                           score
                    ORDER BY score DESC
                    LIMIT $limit
                    """,
                    {"query": escaped, "exclude": existing_ids, "limit": remaining}
                ).data()
                results.extend(more)

        return results[:top_k]

    async def _extract_patterns(self, code: str) -> dict:
        """Use DeepSeek to extract code patterns and build a search query."""
        try:
            response = await self.async_client.chat.completions.create(
                model=MODEL_ID,
                messages=[
                    {"role": "user", "content": EXTRACT_PROMPT % code[:3000]},
                ],
                temperature=0,
                max_tokens=256,
            )
            raw    = response.choices[0].message.content.strip()
            clean  = re.sub(r"```(?:json)?\s*|\s*```", "", raw).strip()
            parsed = json.loads(clean)

            language     = parsed.get("language", "C/C++")
            key_patterns = parsed.get("key_patterns", [])
            search_query = parsed.get("search_query", "")

            # Fallback: if LLM didn't provide a search query, build from patterns
            if not search_query and key_patterns:
                search_query = " ".join(key_patterns[:10])

            # Last fallback: use first 200 chars of code as search query
            if not search_query:
                search_query = re.sub(r'[^\w\s]', ' ', code[:200])

            return {
                "language":     language,
                "search_query": search_query,
                "key_patterns": key_patterns,
            }
        except Exception as exc:
            log.warning("Pattern extraction failed: %s — using code fallback", exc)
            fallback_query = re.sub(r'[^\w\s]', ' ', code[:200])
            return {
                "language":     "C/C++",
                "search_query": fallback_query,
                "key_patterns": [],
            }

    async def aretrieve(self, code: str) -> dict:
        """
        v2 retrieval:
          1. LLM extracts code patterns → builds search query (API call)
          2. Neo4j full-text search finds similar code (local, fast)
          3. Graph edges add CWE/CVE/severity metadata (local, fast)
        """
        extracted    = await self._extract_patterns(code)
        language     = extracted["language"]
        search_query = extracted["search_query"]

        results = self._fulltext_query(search_query, language, self.top_k)

        return {
            "retrieval_language": language,
            "retrieval_method":   "graph_fulltext_routed_v3",
            "retrieved_ids":      [r["id"] for r in results],
            "retrieval_scores":   [round(float(r.get("score", 0)), 4) for r in results],
            "examples": [
                {
                    "rag_id":         r["id"],
                    "is_vulnerable":  r["is_vulnerable"],
                    "cwe":            r.get("cwe", "unknown"),
                    "code":           (r.get("code") or "")[:600],
                    "cvss_severity":  r.get("cvss_severity"),
                    "cvss_score":     r.get("cvss_score"),
                    "cve_id":         r.get("cve_id"),
                    "attack_vector":  r.get("attack_vector"),
                    "score":          round(float(r.get("score", 0)), 4),
                }
                for r in results
            ],
        }


# ── Graph Verifier Agent v2 ───────────────────────────────────────────────────
class GraphVerifierAgent:
    def __init__(self, db_path=DB_PATH, model_id=MODEL_ID,
                 top_k=5, log_every=100, concurrency=20):
        api_key = os.getenv("DEEPSEEK_KEY")
        if not api_key:
            raise EnvironmentError("DEEPSEEK_KEY not found.")
        self.async_client = AsyncOpenAI(api_key=api_key, base_url=DEEPSEEK_URL)
        self.db_path      = Path(db_path)
        self.model_id     = model_id
        self.log_every    = log_every
        self.concurrency  = concurrency

        self.retriever = GraphRetrieverV2(
            neo4j_uri=NEO4J_URI, neo4j_user=NEO4J_USER,
            neo4j_pass=NEO4J_PASS, deepseek_key=api_key, top_k=top_k,
        )

    def _fetch_pending(self, conn, retry_errors, sample_ids=None):
        if sample_ids:
            placeholders = ",".join("?" * len(sample_ids))
            return conn.execute(
                f"""
                SELECT d.sample_id, d.code, d.detector_pred, d.detector_conf
                FROM eval_detector_results d
                WHERE d.sample_id IN ({placeholders})
                  AND d.detector_pred IS NOT NULL AND d.error IS NULL
                ORDER BY d.sample_id
                """,
                sample_ids,
            ).fetchall()
        elif retry_errors:
            return conn.execute(
                """
                SELECT d.sample_id, d.code, d.detector_pred, d.detector_conf
                FROM eval_detector_results d
                LEFT JOIN eval_verifier_results_graph v ON d.sample_id = v.sample_id
                WHERE d.detector_pred IS NOT NULL AND d.error IS NULL
                  AND (v.sample_id IS NULL OR v.verifier_pred IS NULL)
                """
            ).fetchall()
        else:
            return conn.execute(
                """
                SELECT d.sample_id, d.code, d.detector_pred, d.detector_conf
                FROM eval_detector_results d
                LEFT JOIN eval_verifier_results_graph v ON d.sample_id = v.sample_id
                WHERE d.detector_pred IS NOT NULL AND d.error IS NULL
                  AND (v.sample_id IS NULL
                       OR (v.verifier_pred IS NULL AND v.error IS NULL))
                """
            ).fetchall()

    def _save(self, conn, sample_id, detector_pred, detector_conf, result, run_id):
        conn.execute(
            """
            INSERT OR REPLACE INTO eval_verifier_results_graph (
                sample_id, detector_pred, detector_conf,
                verifier_pred, verifier_conf, decision, was_override,
                patterns_found, pattern_count, risk_score,
                evidence_json, risk_assessment,
                retrieval_method, retrieval_language, retrieved_ids, retrieval_scores,
                raw_response, verifier_model, latency_ms, error,
                run_id, created_at
            ) VALUES (
                :sample_id, :detector_pred, :detector_conf,
                :verifier_pred, :verifier_conf, :decision, :was_override,
                :patterns_found, :pattern_count, :risk_score,
                :evidence_json, :risk_assessment,
                :retrieval_method, :retrieval_language, :retrieved_ids, :retrieval_scores,
                :raw_response, :verifier_model, :latency_ms, :error,
                :run_id, :created_at
            )
            """,
            {
                **result,
                "sample_id":     sample_id,
                "detector_pred": detector_pred,
                "detector_conf": detector_conf,
                "run_id":        run_id,
                "created_at":    datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
        )
        conn.commit()

    @staticmethod
    def _error_result(error_msg, latency_ms, model_id):
        return {
            "verifier_pred": None, "verifier_conf": None,
            "decision": None, "was_override": None,
            "risk_assessment": None, "evidence_json": None,
            "patterns_found": None, "pattern_count": None,
            "risk_score": None, "retrieval_method": None,
            "retrieval_language": None,
            "retrieved_ids": json.dumps([]),
            "retrieval_scores": json.dumps([]),
            "raw_response": None,
            "verifier_model": model_id,
            "latency_ms": latency_ms,
            "error": error_msg,
        }

    async def _acall_api(self, code, detector_pred, detector_conf, rag):
        t0     = time.monotonic()
        prompt = _build_prompt(code, detector_pred, detector_conf, rag)
        try:
            response = await self.async_client.chat.completions.create(
                model=self.model_id,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt},
                ],
                temperature=0,
                max_tokens=1024,
            )
            latency_ms = int((time.monotonic() - t0) * 1000)
            raw_text   = response.choices[0].message.content.strip()
            clean      = re.sub(r"```(?:json)?\s*|\s*```", "", raw_text).strip()
            parsed     = json.loads(clean)

            pred       = int(parsed["label"])
            confidence = max(0.0, min(1.0, float(parsed["confidence"])))
            reasoning  = str(parsed.get("reasoning", ""))
            cwe        = parsed.get("cwe_detected") or None
            key_ev     = str(parsed.get("key_evidence", ""))
            override   = bool(parsed.get("override", pred != detector_pred))

            return {
                "verifier_pred":      pred,
                "verifier_conf":      confidence,
                "decision":           (
                    f"{'OVERRIDE' if override else 'AGREE'}: "
                    f"{'VULNERABLE' if pred == 1 else 'SAFE'} (conf={confidence:.3f})"
                ),
                "was_override":       int(override),
                "risk_assessment":    cwe or "",
                "evidence_json":      json.dumps({
                    "reasoning": reasoning, "key_evidence": key_ev, "cwe": cwe,
                }),
                "patterns_found":     json.dumps(
                    [ex["cwe"] for ex in rag["examples"] if ex["is_vulnerable"]]
                ),
                "pattern_count":      len([ex for ex in rag["examples"] if ex["is_vulnerable"]]),
                "risk_score":         rag["retrieval_scores"][0] if rag["retrieval_scores"] else 0.0,
                "retrieval_method":   rag["retrieval_method"],
                "retrieval_language": rag["retrieval_language"],
                "retrieved_ids":      json.dumps(rag["retrieved_ids"]),
                "retrieval_scores":   json.dumps(rag["retrieval_scores"]),
                "raw_response":       json.dumps(response.model_dump(), default=str),
                "verifier_model":     self.model_id,
                "latency_ms":         latency_ms,
                "error":              None,
            }
        except Exception as exc:
            latency_ms = int((time.monotonic() - t0) * 1000)
            log.warning("API error: %s", exc)
            return {
                **self._error_result(str(exc), latency_ms, self.model_id),
                "retrieval_method":   rag.get("retrieval_method"),
                "retrieval_language": rag.get("retrieval_language"),
                "retrieved_ids":      json.dumps(rag.get("retrieved_ids", [])),
                "retrieval_scores":   json.dumps(rag.get("retrieval_scores", [])),
            }

    async def _arun(self, rows, run_id):
        total     = len(rows)
        sem       = asyncio.Semaphore(self.concurrency)
        conn      = sqlite3.connect(self.db_path)
        processed = errors = overrides = done = 0

        async def process_one(sample_id, code, detector_pred, detector_conf):
            async with sem:
                t0 = time.monotonic()
                try:
                    rag    = await self.retriever.aretrieve(code)
                    result = await self._acall_api(
                        code, detector_pred, detector_conf or 0.5, rag
                    )
                except Exception as exc:
                    latency_ms = int((time.monotonic() - t0) * 1000)
                    log.warning("Sample %s failed: %s", sample_id, exc)
                    result = self._error_result(
                        f"Graph retrieval error: {exc}", latency_ms, self.model_id
                    )
                return sample_id, detector_pred, detector_conf, result

        tasks = [asyncio.create_task(process_one(*row)) for row in rows]

        for coro in asyncio.as_completed(tasks):
            sample_id, det_pred, det_conf, result = await coro
            self._save(conn, sample_id, det_pred, det_conf or 0.5, result, run_id)

            done += 1
            if result["error"]:
                errors += 1
            else:
                processed += 1
                if result["was_override"]:
                    overrides += 1

            if done % self.log_every == 0 or done == total:
                log.info(
                    "Progress %d/%d (%.1f%%)  ok=%d  err=%d  overrides=%d",
                    done, total, done / total * 100, processed, errors, overrides,
                )

        conn.close()
        return {"processed": processed, "errors": errors, "overrides": overrides}

    def run(self, run_id=None, limit=None, retry_errors=False, sample_ids=None):
        run_id = run_id or f"graph_v3_{uuid.uuid4().hex[:8]}"
        log.info("=" * 60)
        log.info("MAF-V Graph RAG Verifier v3  [fulltext + language routing + graph enrichment]")
        log.info("  run_id      : %s", run_id)
        log.info("  model       : %s", self.model_id)
        log.info("  db          : %s", self.db_path)
        log.info("  neo4j       : %s", NEO4J_URI)
        log.info("  concurrency : %d", self.concurrency)
        log.info("=" * 60)

        conn = sqlite3.connect(self.db_path)
        rows = self._fetch_pending(conn, retry_errors, sample_ids)
        conn.close()

        if limit:
            rows = rows[:limit]
        total = len(rows)
        log.info("Pending samples: %d", total)
        if total == 0:
            log.info("Nothing to process.")
            return {"run_id": run_id, "processed": 0, "errors": 0, "total": 0}

        stats = asyncio.run(self._arun(rows, run_id))

        log.info("=" * 60)
        log.info("Done.  processed=%d  errors=%d  overrides=%d  run_id=%s",
                 stats["processed"], stats["errors"], stats["overrides"], run_id)
        log.info("=" * 60)

        self.retriever.close()
        return {"run_id": run_id, "total": total, **stats}


def main():
    parser = argparse.ArgumentParser(
        description="MAF-V Graph RAG Verifier v2 — Fulltext + Graph Enrichment"
    )
    parser.add_argument("--db-path",      default=str(DB_PATH))
    parser.add_argument("--top-k",        type=int, default=5)
    parser.add_argument("--log-every",    type=int, default=100)
    parser.add_argument("--run-id",       default=None)
    parser.add_argument("--limit",        type=int, default=None)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--concurrency",  type=int, default=20)
    parser.add_argument("--sample-ids",   default=None)
    args = parser.parse_args()

    sample_ids = [int(x) for x in args.sample_ids.split(",")] if args.sample_ids else None

    agent = GraphVerifierAgent(
        db_path=Path(args.db_path),
        top_k=args.top_k,
        log_every=args.log_every,
        concurrency=args.concurrency,
    )
    agent.run(
        run_id=args.run_id,
        limit=args.limit,
        retry_errors=args.retry_errors,
        sample_ids=sample_ids,
    )


if __name__ == "__main__":
    main()