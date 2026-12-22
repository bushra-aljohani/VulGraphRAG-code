"""
Graph RAG Verifier Agent v4 — MAF-V
=====================================
Uses CodeBERT vector embeddings + Neo4j vector index for semantic
code similarity search, enriched with graph metadata.

v3: Lucene fulltext (keyword matching) + language routing
v4: CodeBERT vector search (semantic matching) + language routing
    + graph metadata enrichment (CWE, CVE, severity, attack vector)

Writes to: eval_verifier_results_graph

Prerequisites:
    - All samples embedded with CodeBERT (embed_samples.py)
    - Vector index created: sample_code_vector (768-dim, cosine)

Usage:
    python verifier_graph_v4.py --limit 20         # test
    python verifier_graph_v4.py                     # full run
    python verifier_graph_v4.py --concurrency 20    # parallel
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

import torch
from dotenv import load_dotenv
from neo4j import GraphDatabase
from openai import AsyncOpenAI
from transformers import AutoTokenizer, AutoModel

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_ID     = "deepseek-chat"
DEEPSEEK_URL = "https://api.deepseek.com"
DB_PATH      = Path(__file__).resolve().parents[2] / "datasets.db"
NEO4J_URI    = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER   = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASS   = os.getenv("NEO4J_PASSWORD")
CODEBERT     = "microsoft/codebert-base"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("verifier-graph-v4")


# ── System prompt (same across all verifier versions) ─────────────────────────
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
            f" | Similarity: {ex.get('score', 0):.4f} ---\n"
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
1. Study the retrieved examples above — they are the most semantically similar
   cases from a knowledge graph containing 524K real vulnerability samples,
   found via CodeBERT vector similarity and enriched with CVE severity scores
   and CWE classifications.
2. Does the query code share the vulnerability pattern of any VULNERABLE example?
3. Does it more closely match the structure of any SAFE example?
4. Determine whether the baseline detector's prediction ({det_label}) is correct.
5. If vulnerable, identify the specific CWE category.

Think step by step. Cite which retrieved example(s) most support your verdict.
Respond with ONLY the JSON object described in your system prompt.\
"""


# ── CodeBERT Embedder ─────────────────────────────────────────────────────────
class CodeEmbedder:
    """Lightweight CodeBERT wrapper for query-time embedding."""

    def __init__(self, model_name=CODEBERT):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        log.info("Loading CodeBERT on %s ...", self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        log.info("  CodeBERT ready.")

    @torch.no_grad()
    def embed(self, code: str) -> list[float]:
        """Embed a single code string → 768-dim vector."""
        truncated = code[:2000] if code else ""
        inputs = self.tokenizer(
            truncated,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.device)
        outputs = self.model(**inputs)
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        return cls_embedding.cpu().squeeze().tolist()


# ── Vector Graph Retriever ────────────────────────────────────────────────────
class VectorGraphRetriever:
    """
    v4: CodeBERT vector search + language routing + graph enrichment.
    No LLM call for routing — language is detected from the code by
    a simple heuristic, and CodeBERT embedding handles the search.
    Only one LLM call per sample (verification), not two.
    """

    def __init__(self, neo4j_uri, neo4j_user, neo4j_pass, top_k=5):
        self.driver   = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_pass))
        self.top_k    = top_k
        self.embedder = CodeEmbedder()
        self._verify_index()
        log.info("Vector graph retriever ready.")

    def _verify_index(self):
        with self.driver.session() as session:
            result = session.run(
                "SHOW INDEXES YIELD name, state "
                "WHERE name = 'sample_code_vector' "
                "RETURN name, state"
            ).data()
            if not result:
                raise RuntimeError("Vector index 'sample_code_vector' not found.")
            state = result[0]["state"]
            if state != "ONLINE":
                raise RuntimeError(f"Vector index state: '{state}', not ONLINE.")
            log.info("  Vector index: ONLINE")

    def close(self):
        self.driver.close()

    def _detect_language(self, code: str) -> str:
        """Simple heuristic language detection (no LLM call needed)."""
        code_lower = code.lower()
        if "import java." in code_lower or "public class " in code_lower or "system.out" in code_lower:
            return "Java"
        if "import " in code_lower and ("def " in code_lower or "print(" in code_lower):
            return "Python"
        if "function " in code_lower or "const " in code_lower or "=>" in code_lower or "require(" in code_lower:
            return "JavaScript"
        if "using system" in code_lower or "namespace " in code_lower:
            return "C#"
        return "C/C++"

    def _vector_query(self, embedding: list, language: str, top_k: int) -> list:
        """Vector similarity search with language filter + graph enrichment."""
        with self.driver.session() as session:
            # Step 1: Vector search within language (hard filter)
            results = session.run(
                """
                CALL db.index.vector.queryNodes('sample_code_vector', $k_expanded, $embedding)
                YIELD node AS s, score

                MATCH (s)-[:WRITTEN_IN]->(l:Language {name: $language})

                OPTIONAL MATCH (s)-[:HAS_CWE]->(c:CWE)
                OPTIONAL MATCH (s)-[:HAS_CVE]->(v:CVE)
                OPTIONAL MATCH (s)-[:HAS_ATTACK_VECTOR]->(a:AttackVector)

                WITH s, score, l,
                     collect(DISTINCT c.id) AS cwes,
                     head(collect(v.cvss_score)) AS cvss_score,
                     head(collect(v.cvss_severity)) AS cvss_severity,
                     head(collect(v.id)) AS cve_id,
                     head(collect(a.name)) AS attack_vector

                RETURN s.id AS id, s.code AS code, s.is_vulnerable AS is_vulnerable,
                       head(cwes) AS cwe, cwes, l.name AS language,
                       cvss_score, cvss_severity, cve_id, attack_vector,
                       score
                ORDER BY score DESC
                LIMIT $limit
                """,
                {"embedding": embedding, "language": language,
                 "k_expanded": top_k * 3, "limit": top_k}
            ).data()

            # Step 2: Fallback if not enough results
            if len(results) < top_k:
                remaining = top_k - len(results)
                existing_ids = [r["id"] for r in results]
                more = session.run(
                    """
                    CALL db.index.vector.queryNodes('sample_code_vector', $k_expanded, $embedding)
                    YIELD node AS s, score

                    WHERE NOT s.id IN $exclude

                    OPTIONAL MATCH (s)-[:WRITTEN_IN]->(l:Language)
                    OPTIONAL MATCH (s)-[:HAS_CWE]->(c:CWE)
                    OPTIONAL MATCH (s)-[:HAS_CVE]->(v:CVE)
                    OPTIONAL MATCH (s)-[:HAS_ATTACK_VECTOR]->(a:AttackVector)

                    WITH s, score, l,
                         collect(DISTINCT c.id) AS cwes,
                         head(collect(v.cvss_score)) AS cvss_score,
                         head(collect(v.cvss_severity)) AS cvss_severity,
                         head(collect(v.id)) AS cve_id,
                         head(collect(a.name)) AS attack_vector

                    RETURN s.id AS id, s.code AS code, s.is_vulnerable AS is_vulnerable,
                           head(cwes) AS cwe, cwes, l.name AS language,
                           cvss_score, cvss_severity, cve_id, attack_vector,
                           score
                    ORDER BY score DESC
                    LIMIT $limit
                    """,
                    {"embedding": embedding, "exclude": existing_ids,
                     "k_expanded": remaining * 3, "limit": remaining}
                ).data()
                results.extend(more)

        return results[:top_k]

    async def aretrieve(self, code: str) -> dict:
        """
        v4 retrieval (truly async):
          1. Detect language (heuristic — no LLM call)
          2. Embed code with CodeBERT (offloaded to thread pool)
          3. Vector search in Neo4j (offloaded to thread pool)
          4. Graph edges add CWE/CVE/severity metadata
        """
        loop = asyncio.get_event_loop()

        # Step 1: Language detection (free, instant)
        language = self._detect_language(code)

        # Step 2: Embed query code (offload to thread — doesn't block event loop)
        embedding = await loop.run_in_executor(None, self.embedder.embed, code)

        # Step 3 + 4: Vector search + graph enrichment (offload to thread)
        results = await loop.run_in_executor(
            None, self._vector_query, embedding, language, self.top_k
        )

        return {
            "retrieval_language": language,
            "retrieval_method":   "graph_vector_v4",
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


# ── Graph Verifier Agent v4 ───────────────────────────────────────────────────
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

        self.retriever = VectorGraphRetriever(
            neo4j_uri=NEO4J_URI, neo4j_user=NEO4J_USER,
            neo4j_pass=NEO4J_PASS, top_k=top_k,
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
                        f"Vector retrieval error: {exc}", latency_ms, self.model_id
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
        run_id = run_id or f"graph_v4_{uuid.uuid4().hex[:8]}"
        log.info("=" * 60)
        log.info("MAF-V Graph RAG Verifier v4  [CodeBERT vector + graph enrichment]")
        log.info("  run_id      : %s", run_id)
        log.info("  model       : %s", self.model_id)
        log.info("  embedding   : %s", CODEBERT)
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
        description="MAF-V Graph RAG Verifier v4 — CodeBERT Vector + Graph"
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