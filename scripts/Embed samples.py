"""
Embed Code Samples with CodeBERT → Store in Neo4j
===================================================
Generates vector embeddings for code samples using microsoft/codebert-base
and stores them as properties on Sample nodes in Neo4j for vector search.

Steps:
  1. Load CodeBERT model (local, free)
  2. Read code from Sample nodes in Neo4j (or SQLite)
  3. Generate 768-dim embeddings
  4. Store embeddings back on Sample nodes
  5. Create vector index in Neo4j

Usage:
    python embed_samples.py --limit 100        # test with 100
    python embed_samples.py                    # full 524K
    python embed_samples.py --batch 64         # adjust batch size
    python embed_samples.py --create-index     # create vector index only
"""

import argparse
import logging
import sqlite3
import time
from pathlib import Path

import torch
from neo4j import GraphDatabase
from transformers import AutoTokenizer, AutoModel

import os

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("embedder")

# ── Config ────────────────────────────────────────────────────────────────────
DB_PATH    = Path(__file__).resolve().parents[1] / "datasets.db"
NEO4J_URI  = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASS = os.getenv("NEO4J_PASSWORD")
MODEL_NAME = "microsoft/codebert-base"
EMBED_DIM  = 768
MAX_TOKENS = 512  # CodeBERT max sequence length


class CodeEmbedder:
    def __init__(self, model_name=MODEL_NAME, device=None):
        log.info("Loading CodeBERT model: %s", model_name)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        log.info("  Device: %s", self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        log.info("  Model loaded.")

    @torch.no_grad()
    def embed_batch(self, codes: list[str]) -> list[list[float]]:
        """Embed a batch of code strings → list of 768-dim vectors."""
        # Truncate long code before tokenizing
        truncated = [c[:2000] if c else "" for c in codes]

        inputs = self.tokenizer(
            truncated,
            padding=True,
            truncation=True,
            max_length=MAX_TOKENS,
            return_tensors="pt",
        ).to(self.device)

        outputs = self.model(**inputs)

        # Use [CLS] token embedding as the code representation
        cls_embeddings = outputs.last_hidden_state[:, 0, :]

        return cls_embeddings.cpu().tolist()


class GraphEmbeddingBuilder:
    def __init__(self, sqlite_path, neo4j_uri, neo4j_user, neo4j_pass,
                 batch_size=32, device=None):
        self.sqlite_path = Path(sqlite_path)
        self.driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_pass))
        self.batch_size = batch_size
        self.embedder = CodeEmbedder(device=device)

    def close(self):
        self.driver.close()

    def run_query(self, query, params=None):
        with self.driver.session() as session:
            return session.run(query, params or {}).data()

    def create_vector_index(self):
        """Create Neo4j vector index on Sample.embedding."""
        log.info("Creating vector index ...")
        try:
            self.run_query(
                """
                CREATE VECTOR INDEX sample_code_vector IF NOT EXISTS
                FOR (s:Sample) ON (s.embedding)
                OPTIONS {indexConfig: {
                    `vector.dimensions`: 768,
                    `vector.similarity_function`: 'cosine'
                }}
                """
            )
            log.info("  Vector index created (or already exists).")
        except Exception as e:
            log.warning("  Vector index creation: %s", e)

    def check_vector_index(self):
        """Check if vector index is ONLINE."""
        result = self.run_query(
            "SHOW INDEXES YIELD name, state "
            "WHERE name = 'sample_code_vector' "
            "RETURN name, state"
        )
        if result:
            log.info("  Vector index: %s", result[0]["state"])
            return result[0]["state"] == "ONLINE"
        log.warning("  Vector index not found.")
        return False

    def count_embedded(self):
        """Count samples that already have embeddings."""
        result = self.run_query(
            "MATCH (s:Sample) WHERE s.embedding IS NOT NULL "
            "RETURN count(s) AS n"
        )
        return result[0]["n"] if result else 0

    def count_total(self):
        """Count total samples."""
        result = self.run_query(
            "MATCH (s:Sample) RETURN count(s) AS n"
        )
        return result[0]["n"] if result else 0

    def embed_and_store(self, limit=None, skip_existing=True):
        """
        Read code from SQLite in batches, embed with CodeBERT, store in Neo4j.
        Memory-safe: streams from SQLite cursor, never loads all rows at once.
        Deterministic: ORDER BY id ensures reproducible subsets with LIMIT.
        """
        t0 = time.monotonic()
        conn = sqlite3.connect(self.sqlite_path)

        # Get IDs already embedded (streamed from Neo4j)
        embedded_ids = set()
        if skip_existing:
            result = self.run_query(
                "MATCH (s:Sample) WHERE s.embedding IS NOT NULL "
                "RETURN s.id AS id"
            )
            embedded_ids = {r["id"] for r in result}
            log.info("  Already embedded: %d", len(embedded_ids))

        # Stream from SQLite with ORDER BY for reproducibility
        sql = (
            "SELECT id, code FROM rag_index_final "
            "WHERE code IS NOT NULL AND LENGTH(code) > 10 "
            "ORDER BY id"
        )
        if limit:
            sql += f" LIMIT {limit}"

        cursor = conn.execute(sql)

        # Count total for progress (cheap query)
        count_sql = (
            "SELECT COUNT(*) FROM rag_index_final "
            "WHERE code IS NOT NULL AND LENGTH(code) > 10"
        )
        if limit:
            count_sql += f" LIMIT {limit}"
        total_available = conn.execute(count_sql).fetchone()[0]
        total_available = min(total_available, limit) if limit else total_available
        log.info("  Total available: %d (minus already embedded)", total_available)

        processed = 0
        skipped = 0

        while True:
            # Read one batch from SQLite cursor (memory-safe)
            rows = cursor.fetchmany(self.batch_size)
            if not rows:
                break

            # Filter out already embedded
            if skip_existing:
                rows = [(rid, code) for rid, code in rows if rid not in embedded_ids]

            if not rows:
                skipped += self.batch_size
                continue

            ids = [r[0] for r in rows]
            codes = [r[1] or "" for r in rows]

            # Embed
            embeddings = self.embedder.embed_batch(codes)

            # Store in Neo4j
            batch = [
                {"id": sid, "embedding": emb}
                for sid, emb in zip(ids, embeddings)
            ]
            self.run_query(
                """
                UNWIND $batch AS row
                MATCH (s:Sample {id: row.id})
                SET s.embedding = row.embedding
                """,
                {"batch": batch},
            )

            processed += len(rows)
            if processed % (self.batch_size * 10) == 0 or processed >= total_available:
                elapsed = time.monotonic() - t0
                rate = processed / elapsed if elapsed else 0
                eta = (total_available - processed) / rate if rate else 0
                log.info(
                    "    %d/%d (%.1f%%)  rate=%.1f/s  elapsed=%.0fs  eta=%.0fs",
                    processed, total_available, 100 * processed / total_available,
                    rate, elapsed, eta,
                )

        conn.close()
        elapsed = time.monotonic() - t0
        log.info("  Done. %d samples embedded in %.1f minutes (%.1f/s)",
                 processed, elapsed / 60, processed / elapsed if elapsed else 0)

    def verify(self):
        """Verify embedding status."""
        total = self.count_total()
        embedded = self.count_embedded()
        log.info("=" * 60)
        log.info("Verification")
        log.info("  Total samples   : %d", total)
        log.info("  With embeddings : %d (%.1f%%)", embedded,
                 100 * embedded / total if total else 0)
        log.info("  Missing         : %d", total - embedded)
        self.check_vector_index()
        log.info("=" * 60)

    def test_vector_search(self, query_code: str, top_k: int = 5):
        """Test vector search with a sample query. Deduplicates by sample ID."""
        log.info("Testing vector search ...")
        embedding = self.embedder.embed_batch([query_code])[0]

        results = self.run_query(
            """
            CALL db.index.vector.queryNodes('sample_code_vector', $k, $embedding)
            YIELD node AS s, score

            OPTIONAL MATCH (s)-[:HAS_CWE]->(c:CWE)
            OPTIONAL MATCH (s)-[:WRITTEN_IN]->(l:Language)

            WITH s, score, l,
                 collect(DISTINCT c.id) AS cwes

            RETURN s.id AS id, s.is_vulnerable AS is_vulnerable,
                   cwes, l.name AS language, score
            ORDER BY score DESC
            """,
            {"k": top_k, "embedding": embedding},
        )

        log.info("  Results:")
        for r in results:
            vuln = "VULN" if r["is_vulnerable"] else "SAFE"
            cwe_str = ", ".join(r["cwes"]) if r["cwes"] else "unknown"
            log.info("    id=%d  %s  cwe=%s  lang=%s  score=%.4f",
                     r["id"], vuln, cwe_str, r["language"], r["score"])

        return results


def main():
    parser = argparse.ArgumentParser(
        description="Embed code samples with CodeBERT → Neo4j"
    )
    parser.add_argument("--sqlite",       default=str(DB_PATH))
    parser.add_argument("--limit",        type=int, default=None)
    parser.add_argument("--batch",        type=int, default=32)
    parser.add_argument("--device",       default=None,
                        help="cpu or cuda (auto-detect if not set)")
    parser.add_argument("--create-index", action="store_true",
                        help="Create vector index only")
    parser.add_argument("--verify",       action="store_true",
                        help="Check embedding status only")
    parser.add_argument("--test",         action="store_true",
                        help="Run a test vector search")
    args = parser.parse_args()

    builder = GraphEmbeddingBuilder(
        sqlite_path=args.sqlite,
        neo4j_uri=NEO4J_URI,
        neo4j_user=NEO4J_USER,
        neo4j_pass=NEO4J_PASS,
        batch_size=args.batch,
        device=args.device,
    )

    try:
        if args.create_index:
            builder.create_vector_index()
        elif args.verify:
            builder.verify()
        elif args.test:
            # Test with a simple vulnerable C code
            test_code = """
            void process_input(char *input) {
                char buffer[64];
                strcpy(buffer, input);
                printf("Processed: %s\\n", buffer);
            }
            """
            builder.test_vector_search(test_code)
        else:
            log.info("=" * 60)
            log.info("CodeBERT Embedding Builder")
            log.info("  Model  : %s", MODEL_NAME)
            log.info("  Dims   : %d", EMBED_DIM)
            log.info("  Batch  : %d", args.batch)
            if args.limit:
                log.info("  LIMIT  : %d (test mode)", args.limit)
            log.info("=" * 60)

            builder.embed_and_store(limit=args.limit)
            builder.create_vector_index()
            builder.verify()
    finally:
        builder.close()


if __name__ == "__main__":
    main()