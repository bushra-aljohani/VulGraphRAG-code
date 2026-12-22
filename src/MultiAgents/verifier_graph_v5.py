"""
Graph RAG Verifier Agent v5 — MAF-V
===================================
Neo4j-native Hybrid Graph RAG with LLM Language Router:
    1) DeepSeek LLM routes each query code snippet to a programming language
    2) Neo4j full-text index over Sample.code
    3) Neo4j vector index over Sample.embedding using CodeBERT
    4) Reciprocal Rank Fusion (RRF)
    5) Graph metadata enrichment: CWE, CVE, CVSS, AttackVector, Language
    6) DeepSeek verifier

Writes to: eval_verifier_results_graph_v5

Run 20 samples:
    python verifier_graph_v5.py --limit 20 --concurrency 3 --run-id graph_v5_llmrouter_test20

Run specific samples:
    python verifier_graph_v5.py --sample-ids 3765,3773 --concurrency 2 --run-id graph_v5_llmrouter_specific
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
from typing import Optional

import torch
from dotenv import load_dotenv
from neo4j import GraphDatabase
from openai import AsyncOpenAI
from transformers import AutoTokenizer, AutoModel

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_ID = "deepseek-chat"
DEEPSEEK_URL = "https://api.deepseek.com"
DB_PATH = Path(__file__).resolve().parents[2] / "datasets.db"

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASS = os.getenv("NEO4J_PASSWORD")

CODEBERT = "microsoft/codebert-base"
OUTPUT_TABLE = "eval_verifier_results_graph_v5"

FULLTEXT_INDEX = "sample_code_fulltext"
VECTOR_INDEX = "sample_code_vector"

LANGUAGES = ["C/C++", "Java", "Python", "JavaScript", "C#"]
FALLBACK_LANG = "C/C++"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("verifier-graph-v5")


# ── Recall-oriented verifier prompt ───────────────────────────────────────────
SYSTEM_PROMPT = """\
You are a security code analysis expert performing second-opinion verification.

You will receive:
(1) the baseline detector prediction,
(2) retrieved evidence from a Neo4j vulnerability knowledge graph,
(3) the code to verify.

Important policy:
Prioritize vulnerability recall. If there is a credible exploit path, unsafe API use,
memory-safety issue, injection risk, unsafe deserialization, insecure crypto, race
condition, privilege/authentication flaw, or CWE-consistent vulnerability pattern,
label the code as vulnerable.

Do not label code SAFE merely because the retrieved examples are not identical.
If retrieved vulnerable examples show a meaningfully similar risky pattern, you may
override a SAFE baseline detector prediction.

Return SAFE only when:
1. no credible exploit path exists, and
2. retrieved evidence does not support a similar vulnerability pattern, and
3. the code appears protected by validation, bounds checks, sanitization,
   authorization checks, or safe APIs.

Respond ONLY with a valid JSON object:
{
  "label": <0 or 1>,
  "confidence": <float 0.0-1.0>,
  "reasoning": "<brief evidence-based explanation citing retrieved examples>",
  "cwe_detected": "<CWE-XXX or null>",
  "override": <true or false>,
  "key_evidence": "<specific code line or pattern that determined the verdict>"
}

label=1 means vulnerable.
label=0 means safe.
override=true if your verdict differs from the baseline detector prediction.\
"""


def _build_prompt(code: str, detector_pred: int, detector_conf: float, rag: dict) -> str:
    det_label = "VULNERABLE (1)" if detector_pred == 1 else "SAFE (0)"

    examples_block = ""
    for i, ex in enumerate(rag["examples"], 1):
        vuln_tag = "VULNERABLE" if ex["is_vulnerable"] else "SAFE"
        sources = ",".join(ex.get("sources", []))
        severity = f" | Severity: {ex.get('cvss_severity', 'N/A')}" if ex.get("cvss_severity") else ""
        attack = f" | Attack: {ex.get('attack_vector', 'N/A')}" if ex.get("attack_vector") else ""
        cve = f" | CVE: {ex.get('cve_id', 'N/A')}" if ex.get("cve_id") else ""
        lang = f" | Lang: {ex.get('language', 'N/A')}" if ex.get("language") else ""

        examples_block += (
            f"\n--- Example {i} [{vuln_tag}] | CWE: {ex.get('cwe', 'unknown')}"
            f"{lang}{severity}{attack}{cve}"
            f" | RRF: {ex.get('rrf_score', 0):.6f}"
            f" | Sources: {sources}"
            f" | FT: {ex.get('fulltext_score', 0):.4f}"
            f" | Vec: {ex.get('vector_score', 0):.4f} ---\n"
            f"{ex.get('code', '')[:800]}\n"
        )

    return f"""\
=== BASELINE DETECTOR PREDICTION ===
Prediction : {det_label}
Confidence : {detector_conf:.4f}
Note       : Zero-shot binary classifier.

=== RETRIEVED GRAPH EVIDENCE ===
Method             : {rag["retrieval_method"]}
Routed language    : {rag["retrieval_language"]}
Fulltext index     : {FULLTEXT_INDEX}
Vector index       : {VECTOR_INDEX}
Fusion             : Reciprocal Rank Fusion

{examples_block}

=== CODE TO VERIFY ===
<code>
{code[:5000]}
</code>

=== VERIFICATION INSTRUCTIONS ===
1. Compare the query code with the retrieved VULNERABLE and SAFE examples.
2. Give strong weight to concrete risky APIs, missing checks, unsafe memory use,
   injection patterns, deserialization, insecure crypto, and CWE-consistent patterns.
3. Use retrieved SAFE examples only if they show the same structure plus clear protections.
4. Decide whether the baseline detector prediction ({det_label}) is correct.
5. If vulnerable, identify the most likely CWE.

Respond ONLY with the JSON object required by the system prompt.\
"""


# ── LLM Language Router ───────────────────────────────────────────────────────
class LLMLanguageRouter:
    """
    DeepSeek-based language router.
    This mirrors the spirit of the BM25 verifier's LLM router, but returns only
    one language label to guide Neo4j hybrid retrieval.
    """

    def __init__(self, async_client: AsyncOpenAI, model_id: str = MODEL_ID):
        self.async_client = async_client
        self.model_id = model_id

    async def detect_language(self, code: str) -> str:
        prompt = f"""\
You are a programming language router for vulnerability detection.

Choose exactly one language for the code snippet:
- C/C++
- Java
- Python
- JavaScript
- C#

Important distinctions:
- Do NOT classify C/C++ as JavaScript just because it contains "const".
- C/C++ often contains: #include, ->, *, malloc, free, sizeof, struct, static int, const char, skb, nlmsg, pthread, mutex, pointer dereference.
- JavaScript often contains: function, require, module.exports, document, window, console.log, =>, let, npm/node APIs.
- Java often contains: public class, private class, import java.*, System.out, throws Exception.
- Python often contains: def name(...):, import os, from x import y, indentation blocks, self.
- C# often contains: using System, namespace, Console.WriteLine, public class with C# style properties.

Return ONLY one label from the list. No explanation.

Code:
```text
{(code or '')[:2500]}
```"""

        try:
            response = await self.async_client.chat.completions.create(
                model=self.model_id,
                messages=[
                    {"role": "system", "content": "Return only one programming language label."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_tokens=10,
            )
            lang = response.choices[0].message.content.strip()
            lang = lang.replace("```", "").strip()
            return self._normalize_language(lang)

        except Exception as exc:
            log.warning("LLM language routing failed: %s", exc)
            return FALLBACK_LANG

    @staticmethod
    def _normalize_language(lang: str) -> str:
        raw = (lang or "").strip()
        if raw in LANGUAGES:
            return raw

        low = raw.lower().replace(" ", "")
        if low in {"c", "c++", "cpp", "c/c++", "cc++"}:
            return "C/C++"
        if "c++" in low or "cpp" in low or low == "c":
            return "C/C++"
        if "javascript" in low or "typescript" in low or "js" == low or "ts" == low:
            return "JavaScript"
        if "java" in low and "script" not in low:
            return "Java"
        if "python" in low or low == "py":
            return "Python"
        if "c#" in low or "csharp" in low or "c-sharp" in low:
            return "C#"
        return FALLBACK_LANG


# ── CodeBERT Embedder ─────────────────────────────────────────────────────────
class CodeEmbedder:
    def __init__(self, model_name: str = CODEBERT):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        log.info("Loading CodeBERT on %s ...", self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        log.info("CodeBERT ready.")

    @torch.no_grad()
    def embed(self, code: str) -> list[float]:
        truncated = code[:3000] if code else ""
        inputs = self.tokenizer(
            truncated,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.device)
        outputs = self.model(**inputs)

        # Keep CLS pooling to match your stored v4 embeddings.
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        return cls_embedding.cpu().squeeze().tolist()


# ── Hybrid Neo4j Retriever ────────────────────────────────────────────────────
class HybridGraphRetriever:
    """
    Neo4j-native hybrid retrieval:
        fulltext candidates + vector candidates + RRF fusion + graph enrichment.
    """

    def __init__(
        self,
        neo4j_uri: str,
        neo4j_user: str,
        neo4j_pass: str,
        final_k: int = 20,
        fulltext_k: int = 30,
        vector_k: int = 30,
        rrf_k: int = 60,
    ):
        self.driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_pass))
        self.final_k = final_k
        self.fulltext_k = fulltext_k
        self.vector_k = vector_k
        self.rrf_k = rrf_k
        self.embedder = CodeEmbedder()
        self._verify_indexes()
        log.info(
            "Hybrid retriever ready. final_k=%d fulltext_k=%d vector_k=%d",
            final_k,
            fulltext_k,
            vector_k,
        )

    def close(self):
        self.driver.close()

    def _verify_indexes(self):
        with self.driver.session() as session:
            rows = session.run(
                """
                SHOW INDEXES
                YIELD name, type, state
                WHERE name IN [$fulltext, $vector]
                RETURN name, type, state
                """,
                {"fulltext": FULLTEXT_INDEX, "vector": VECTOR_INDEX},
            ).data()

        found = {r["name"]: r for r in rows}
        for idx in [FULLTEXT_INDEX, VECTOR_INDEX]:
            if idx not in found:
                raise RuntimeError(f"Neo4j index not found: {idx}")
            if found[idx]["state"] != "ONLINE":
                raise RuntimeError(f"Neo4j index {idx} is not ONLINE: {found[idx]}")
            log.info("Index OK: %s (%s)", idx, found[idx]["type"])

    def _fallback_detect_language(self, code: str) -> str:
        """Used only if LLM routing fails or is bypassed."""
        code_text = code or ""
        code_lower = code_text.lower()

        if (
            "import java." in code_lower
            or "public class " in code_lower
            or "system.out" in code_lower
            or "private static" in code_lower
            or "public static void main" in code_lower
        ):
            return "Java"

        if (
            re.search(r"^\s*def\s+\w+\s*\(", code_text, re.MULTILINE)
            or re.search(r"^\s*class\s+\w+\s*:", code_text, re.MULTILINE)
            or "import os" in code_lower
            or ("from " in code_lower and " import " in code_lower)
        ):
            return "Python"

        if (
            "using system" in code_lower
            or "namespace " in code_lower
            or "console.writeline" in code_lower
        ):
            return "C#"

        if (
            "function " in code_lower
            or "=>" in code_lower
            or "require(" in code_lower
            or "module.exports" in code_lower
            or "document." in code_lower
            or "window." in code_lower
            or "console.log" in code_lower
            or "let " in code_lower
        ):
            return "JavaScript"

        return "C/C++"

    @staticmethod
    def _lucene_escape(term: str) -> str:
        # Neo4j fulltext uses Lucene query syntax.
        return re.sub(r'([+\-!(){}\[\]^"~*?:\\/])', r"\\\1", term)

    def _make_fulltext_query(self, code: str, max_terms: int = 50) -> str:
        """
        Extract code-like tokens and build a Lucene OR query.
        Prioritizes API/function-like tokens and security-relevant keywords.
        """
        code = code or ""

        dangerous = [
            "strcpy", "strcat", "sprintf", "vsprintf", "gets", "memcpy", "memmove",
            "malloc", "calloc", "realloc", "free", "delete", "new", "scanf", "sscanf", "strncpy",
            "eval", "exec", "pickle", "loads", "yaml", "deserialize", "ObjectInputStream",
            "Runtime", "innerHTML", "document", "write", "localStorage", "sessionStorage",
            "SELECT", "INSERT", "UPDATE", "DELETE", "WHERE", "query", "executeQuery",
            "open", "read", "write", "path", "join", "nlmsg", "skb", "copy_from_user",
            "copy_to_user", "mutex", "pthread", "lock", "unlock",
        ]

        tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", code)
        tokens = [t for t in tokens if len(t) >= 3]

        seen = set()
        prioritized = []
        lower_code = code.lower()

        for d in dangerous:
            if d.lower() in lower_code and d not in seen:
                prioritized.append(d)
                seen.add(d)

        for t in tokens:
            if t not in seen:
                prioritized.append(t)
                seen.add(t)
            if len(prioritized) >= max_terms:
                break

        if not prioritized:
            return "code OR function OR return"

        escaped = [self._lucene_escape(t) for t in prioritized[:max_terms]]
        return " OR ".join(escaped)

    def _fulltext_query(self, query: str, language: str, limit: int) -> list[dict]:
        """Fulltext retrieval with soft language boost."""
        with self.driver.session() as session:
            rows = session.run(
                """
                CALL db.index.fulltext.queryNodes($index_name, $query, {limit: $expanded})
                YIELD node AS s, score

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

                RETURN s.id AS id,
                       s.code AS code,
                       s.is_vulnerable AS is_vulnerable,
                       head(cwes) AS cwe,
                       cwes AS cwes,
                       l.name AS language,
                       cvss_score,
                       cvss_severity,
                       cve_id,
                       attack_vector,
                       score AS raw_score,
                       score * CASE WHEN l.name = $language THEN 1.10 ELSE 1.0 END AS score
                ORDER BY score DESC
                LIMIT $limit
                """,
                {
                    "index_name": FULLTEXT_INDEX,
                    "query": query,
                    "language": language,
                    "expanded": limit * 4,
                    "limit": limit,
                },
            ).data()

        return rows

    def _vector_query(self, embedding: list[float], language: str, limit: int) -> list[dict]:
        """Vector retrieval with soft language boost."""
        with self.driver.session() as session:
            rows = session.run(
                """
                CALL db.index.vector.queryNodes($index_name, $expanded, $embedding)
                YIELD node AS s, score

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

                RETURN s.id AS id,
                       s.code AS code,
                       s.is_vulnerable AS is_vulnerable,
                       head(cwes) AS cwe,
                       cwes AS cwes,
                       l.name AS language,
                       cvss_score,
                       cvss_severity,
                       cve_id,
                       attack_vector,
                       score AS raw_score,
                       score * CASE WHEN l.name = $language THEN 1.10 ELSE 1.0 END AS score
                ORDER BY score DESC
                LIMIT $limit
                """,
                {
                    "index_name": VECTOR_INDEX,
                    "embedding": embedding,
                    "language": language,
                    "expanded": limit * 4,
                    "limit": limit,
                },
            ).data()

        return rows

    def _rrf_fuse(self, fulltext_rows: list[dict], vector_rows: list[dict]) -> list[dict]:
        scores = {}
        merged = {}

        def add_row(row: dict, source: str, rank: int):
            sid = row.get("id")
            if sid is None:
                return

            scores[sid] = scores.get(sid, 0.0) + 1.0 / (self.rrf_k + rank)

            if sid not in merged:
                merged[sid] = {
                    "rag_id": sid,
                    "is_vulnerable": bool(row.get("is_vulnerable")),
                    "cwe": row.get("cwe") or "unknown",
                    "cwes": row.get("cwes") or [],
                    "language": row.get("language"),
                    "code": (row.get("code") or "")[:1000],
                    "cvss_severity": row.get("cvss_severity"),
                    "cvss_score": row.get("cvss_score"),
                    "cve_id": row.get("cve_id"),
                    "attack_vector": row.get("attack_vector"),
                    "sources": [],
                    "fulltext_score": 0.0,
                    "vector_score": 0.0,
                }

            if source not in merged[sid]["sources"]:
                merged[sid]["sources"].append(source)

            if source == "fulltext":
                merged[sid]["fulltext_score"] = round(float(row.get("score") or 0), 6)
            elif source == "vector":
                merged[sid]["vector_score"] = round(float(row.get("score") or 0), 6)

        for rank, row in enumerate(fulltext_rows, start=1):
            add_row(row, "fulltext", rank)

        for rank, row in enumerate(vector_rows, start=1):
            add_row(row, "vector", rank)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        fused = []
        for sid, score in ranked[: self.final_k]:
            item = merged[sid]
            item["rrf_score"] = round(float(score), 6)
            fused.append(item)

        return fused

    async def aretrieve(self, code: str, language: Optional[str] = None) -> dict:
        loop = asyncio.get_event_loop()

        language = language or self._fallback_detect_language(code)
        if language not in LANGUAGES:
            language = FALLBACK_LANG

        fulltext_query = self._make_fulltext_query(code)
        embedding = await loop.run_in_executor(None, self.embedder.embed, code)

        fulltext_rows, vector_rows = await asyncio.gather(
            loop.run_in_executor(None, self._fulltext_query, fulltext_query, language, self.fulltext_k),
            loop.run_in_executor(None, self._vector_query, embedding, language, self.vector_k),
        )

        fused = self._rrf_fuse(fulltext_rows, vector_rows)

        return {
            "retrieval_language": language,
            "retrieval_method": "graph_hybrid_v5_llm_router_fulltext_vector_rrf",
            "retrieved_ids": [x["rag_id"] for x in fused],
            "retrieval_scores": [x["rrf_score"] for x in fused],
            "examples": fused,
            "debug": {
                "fulltext_query": fulltext_query,
                "fulltext_count": len(fulltext_rows),
                "vector_count": len(vector_rows),
                "fused_count": len(fused),
                "router": "llm",
            },
        }


# ── Verifier Agent ────────────────────────────────────────────────────────────
class GraphVerifierAgentV5:
    def __init__(
        self,
        db_path=DB_PATH,
        model_id: str = MODEL_ID,
        top_k: int = 20,
        fulltext_k: int = 30,
        vector_k: int = 30,
        log_every: int = 100,
        concurrency: int = 8,
    ):
        api_key = os.getenv("DEEPSEEK_KEY")
        if not api_key:
            raise EnvironmentError("DEEPSEEK_KEY not found.")

        self.async_client = AsyncOpenAI(api_key=api_key, base_url=DEEPSEEK_URL)
        self.language_router = LLMLanguageRouter(self.async_client, model_id=model_id)

        self.db_path = Path(db_path)
        self.model_id = model_id
        self.log_every = log_every
        self.concurrency = concurrency

        self.retriever = HybridGraphRetriever(
            neo4j_uri=NEO4J_URI,
            neo4j_user=NEO4J_USER,
            neo4j_pass=NEO4J_PASS,
            final_k=top_k,
            fulltext_k=fulltext_k,
            vector_k=vector_k,
        )

        self._ensure_output_table()

    def _ensure_output_table(self):
        conn = sqlite3.connect(self.db_path)
        try:
            exists = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
                (OUTPUT_TABLE,),
            ).fetchone()

            if not exists:
                log.info("Creating output table: %s", OUTPUT_TABLE)
                conn.execute(
                    f"""
                    CREATE TABLE {OUTPUT_TABLE} AS
                    SELECT *
                    FROM eval_verifier_results_graph
                    WHERE 0
                    """
                )
                conn.commit()
        finally:
            conn.close()

    def _fetch_pending(self, conn, retry_errors: bool = False, sample_ids=None):
        if sample_ids:
            placeholders = ",".join("?" * len(sample_ids))
            return conn.execute(
                f"""
                SELECT d.sample_id, d.code, d.detector_pred, d.detector_conf
                FROM eval_detector_results d
                WHERE d.sample_id IN ({placeholders})
                  AND d.detector_pred IS NOT NULL
                  AND d.error IS NULL
                ORDER BY d.sample_id
                """,
                sample_ids,
            ).fetchall()

        if retry_errors:
            return conn.execute(
                f"""
                SELECT d.sample_id, d.code, d.detector_pred, d.detector_conf
                FROM eval_detector_results d
                LEFT JOIN {OUTPUT_TABLE} v ON d.sample_id = v.sample_id
                WHERE d.detector_pred IS NOT NULL
                  AND d.error IS NULL
                  AND (v.sample_id IS NULL OR v.verifier_pred IS NULL)
                ORDER BY d.sample_id
                """
            ).fetchall()

        return conn.execute(
            f"""
            SELECT d.sample_id, d.code, d.detector_pred, d.detector_conf
            FROM eval_detector_results d
            LEFT JOIN {OUTPUT_TABLE} v ON d.sample_id = v.sample_id
            WHERE d.detector_pred IS NOT NULL
              AND d.error IS NULL
              AND (v.sample_id IS NULL OR (v.verifier_pred IS NULL AND v.error IS NULL))
            ORDER BY d.sample_id
            """
        ).fetchall()

    def _save(self, conn, sample_id, detector_pred, detector_conf, result, run_id):
        conn.execute(
            f"""
            INSERT INTO {OUTPUT_TABLE} (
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
                "sample_id": sample_id,
                "detector_pred": detector_pred,
                "detector_conf": detector_conf,
                "run_id": run_id,
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
        )
        conn.commit()

    @staticmethod
    def _error_result(error_msg, latency_ms, model_id):
        return {
            "verifier_pred": None,
            "verifier_conf": None,
            "decision": None,
            "was_override": None,
            "risk_assessment": None,
            "evidence_json": None,
            "patterns_found": None,
            "pattern_count": None,
            "risk_score": None,
            "retrieval_method": None,
            "retrieval_language": None,
            "retrieved_ids": json.dumps([]),
            "retrieval_scores": json.dumps([]),
            "raw_response": None,
            "verifier_model": model_id,
            "latency_ms": latency_ms,
            "error": error_msg,
        }

    async def _acall_api(self, code, detector_pred, detector_conf, rag):
        t0 = time.monotonic()
        prompt = _build_prompt(code, detector_pred, detector_conf, rag)

        try:
            response = await self.async_client.chat.completions.create(
                model=self.model_id,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_tokens=1024,
            )

            latency_ms = int((time.monotonic() - t0) * 1000)
            raw_text = response.choices[0].message.content.strip()
            clean = re.sub(r"```(?:json)?\s*|\s*```", "", raw_text).strip()
            parsed = json.loads(clean)

            pred = int(parsed["label"])
            confidence = max(0.0, min(1.0, float(parsed["confidence"])))
            reasoning = str(parsed.get("reasoning", ""))
            cwe = parsed.get("cwe_detected") or None
            key_ev = str(parsed.get("key_evidence", ""))
            override = bool(parsed.get("override", pred != detector_pred))

            vuln_examples = [ex for ex in rag["examples"] if ex["is_vulnerable"]]
            top_score = rag["retrieval_scores"][0] if rag["retrieval_scores"] else 0.0

            evidence = {
                "reasoning": reasoning,
                "key_evidence": key_ev,
                "cwe": cwe,
                "retrieval_debug": rag.get("debug", {}),
                "num_examples": len(rag["examples"]),
                "num_vulnerable_examples": len(vuln_examples),
                "top_vulnerable_rank": next(
                    (i + 1 for i, ex in enumerate(rag["examples"]) if ex["is_vulnerable"]),
                    None,
                ),
                "sources_by_rank": [
                    {
                        "rank": i + 1,
                        "rag_id": ex["rag_id"],
                        "is_vulnerable": ex["is_vulnerable"],
                        "cwe": ex.get("cwe"),
                        "language": ex.get("language"),
                        "sources": ex.get("sources", []),
                        "rrf_score": ex.get("rrf_score"),
                        "fulltext_score": ex.get("fulltext_score"),
                        "vector_score": ex.get("vector_score"),
                    }
                    for i, ex in enumerate(rag["examples"])
                ],
            }

            return {
                "verifier_pred": pred,
                "verifier_conf": confidence,
                "decision": (
                    f"{'OVERRIDE' if override else 'AGREE'}: "
                    f"{'VULNERABLE' if pred == 1 else 'SAFE'} (conf={confidence:.3f})"
                ),
                "was_override": int(override),
                "risk_assessment": cwe or "",
                "evidence_json": json.dumps(evidence, ensure_ascii=False),
                "patterns_found": json.dumps(
                    [ex.get("cwe", "unknown") for ex in vuln_examples],
                    ensure_ascii=False,
                ),
                "pattern_count": len(vuln_examples),
                "risk_score": round(float(top_score), 6),
                "retrieval_method": rag["retrieval_method"],
                "retrieval_language": rag["retrieval_language"],
                "retrieved_ids": json.dumps(rag["retrieved_ids"]),
                "retrieval_scores": json.dumps(rag["retrieval_scores"]),
                "raw_response": json.dumps(response.model_dump(), default=str),
                "verifier_model": self.model_id,
                "latency_ms": latency_ms,
                "error": None,
            }

        except Exception as exc:
            latency_ms = int((time.monotonic() - t0) * 1000)
            log.warning("API error: %s", exc)

            return {
                **self._error_result(str(exc), latency_ms, self.model_id),
                "retrieval_method": rag.get("retrieval_method"),
                "retrieval_language": rag.get("retrieval_language"),
                "retrieved_ids": json.dumps(rag.get("retrieved_ids", [])),
                "retrieval_scores": json.dumps(rag.get("retrieval_scores", [])),
            }

    async def _arun(self, rows, run_id):
        total = len(rows)
        sem = asyncio.Semaphore(self.concurrency)
        conn = sqlite3.connect(self.db_path)

        processed = 0
        errors = 0
        overrides = 0
        done = 0

        async def process_one(sample_id, code, detector_pred, detector_conf):
            async with sem:
                t0 = time.monotonic()
                try:
                    # Extra LLM call: language routing.
                    language = await self.language_router.detect_language(code)
                    rag = await self.retriever.aretrieve(code, language=language)
                    result = await self._acall_api(
                        code,
                        int(detector_pred),
                        float(detector_conf or 0.5),
                        rag,
                    )
                except Exception as exc:
                    latency_ms = int((time.monotonic() - t0) * 1000)
                    log.warning("Sample %s failed: %s", sample_id, exc)
                    result = self._error_result(
                        f"Hybrid LLM-router retrieval error: {exc}",
                        latency_ms,
                        self.model_id,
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
                    "Progress %d/%d (%.1f%%) ok=%d err=%d overrides=%d",
                    done,
                    total,
                    done / total * 100,
                    processed,
                    errors,
                    overrides,
                )

        conn.close()
        return {"processed": processed, "errors": errors, "overrides": overrides}

    def run(self, run_id=None, limit=None, retry_errors: bool = False, sample_ids=None):
        run_id = run_id or f"graph_v5_llmrouter_{uuid.uuid4().hex[:8]}"

        log.info("=" * 70)
        log.info("MAF-V Graph RAG Verifier v5 [LLM Router + Neo4j Fulltext + Vector + RRF]")
        log.info("run_id      : %s", run_id)
        log.info("model       : %s", self.model_id)
        log.info("db          : %s", self.db_path)
        log.info("output      : %s", OUTPUT_TABLE)
        log.info("neo4j       : %s", NEO4J_URI)
        log.info("concurrency : %d", self.concurrency)
        log.info("=" * 70)

        conn = sqlite3.connect(self.db_path)
        rows = self._fetch_pending(conn, retry_errors=retry_errors, sample_ids=sample_ids)
        conn.close()

        if limit:
            rows = rows[:limit]

        total = len(rows)
        log.info("Pending samples: %d", total)

        if total == 0:
            log.info("Nothing to process.")
            return {"run_id": run_id, "processed": 0, "errors": 0, "total": 0}

        stats = asyncio.run(self._arun(rows, run_id))

        log.info("=" * 70)
        log.info(
            "Done. processed=%d errors=%d overrides=%d run_id=%s",
            stats["processed"],
            stats["errors"],
            stats["overrides"],
            run_id,
        )
        log.info("=" * 70)

        self.retriever.close()
        return {"run_id": run_id, "total": total, **stats}


def main():
    parser = argparse.ArgumentParser(
        description="MAF-V Graph RAG Verifier v5 — LLM Router + Neo4j Fulltext + Vector + RRF"
    )
    parser.add_argument("--db-path", default=str(DB_PATH))
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--fulltext-k", type=int, default=30)
    parser.add_argument("--vector-k", type=int, default=30)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--sample-ids", default=None)

    args = parser.parse_args()

    sample_ids = [int(x.strip()) for x in args.sample_ids.split(",")] if args.sample_ids else None

    agent = GraphVerifierAgentV5(
        db_path=Path(args.db_path),
        top_k=args.top_k,
        fulltext_k=args.fulltext_k,
        vector_k=args.vector_k,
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
