"""
Build Neo4j Graph from rag_index_final
=======================================
Populates Neo4j with the MAF-V graph schema for Graph RAG evaluation.

Schema:
  Nodes:
    - Sample (524K)        : id, code, is_vulnerable, collection
    - CWE (~600)           : id, name
    - CVE (~50K)           : id, cvss_score, cvss_severity, published
    - Language (4)         : name
    - AttackVector (~4)    : name

  Relationships:
    - Sample -[HAS_CWE]-> CWE
    - Sample -[HAS_CVE]-> CVE
    - Sample -[WRITTEN_IN]-> Language
    - Sample -[HAS_ATTACK_VECTOR]-> AttackVector

Usage:
    python build_graph.py                     # full build
    python build_graph.py --limit 1000        # test with 1000 samples
    python build_graph.py --reset             # clear graph first
"""

import argparse
import logging
import os
import sqlite3
import time
from pathlib import Path

from neo4j import GraphDatabase

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("graph-builder")

# ── Config ────────────────────────────────────────────────────────────────────
DB_PATH        = Path(__file__).resolve().parents[1] / "datasets.db"
NEO4J_URI      = "bolt://localhost:7687"
NEO4J_USER     = "neo4j"
NEO4J_PASS     = os.getenv("NEO4J_PASSWORD")
BATCH_SIZE     = 1000


# ── Graph Builder ─────────────────────────────────────────────────────────────
class GraphBuilder:
    def __init__(self, sqlite_path, neo4j_uri, neo4j_user, neo4j_pass, batch_size=1000):
        self.sqlite_path = Path(sqlite_path)
        self.driver      = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_pass))
        self.batch_size  = batch_size

    def close(self):
        self.driver.close()

    # ── Utility ──────────────────────────────────────────────────────────────
    def run_query(self, query, params=None):
        with self.driver.session() as session:
            return session.run(query, params or {}).data()

    def reset_graph(self):
        log.warning("RESETTING graph — deleting all nodes and relationships in batches")
        
        # First check how many nodes exist
        result = self.run_query("MATCH (n) RETURN count(n) AS total")
        total = result[0]["total"] if result else 0
        log.info("  Found %d nodes to delete", total)
        
        if total == 0:
            log.info("Graph already empty.")
            return
        
        # Delete in very small batches to avoid memory issues
        batch_size = 1000
        deleted_total = 0
        
        while True:
            # Simple batch delete - no return to minimize memory
            with self.driver.session() as session:
                session.run(
                    "MATCH (n) WITH n LIMIT $batch DETACH DELETE n",
                    {"batch": batch_size}
                ).consume()
            
            # Check remaining every 10 batches to reduce overhead
            deleted_total += batch_size
            if deleted_total % 10000 == 0 or deleted_total >= total:
                result = self.run_query("MATCH (n) RETURN count(n) AS remaining")
                remaining = result[0]["remaining"] if result else 0
                log.info("  Progress: %d/%d nodes remaining", remaining, total)
                
                if remaining == 0:
                    break
        
        log.info("Graph cleared.")

    def create_indexes(self):
        log.info("Creating uniqueness constraints and indexes ...")
        constraints = [
            "CREATE CONSTRAINT sample_id IF NOT EXISTS FOR (s:Sample) REQUIRE s.id IS UNIQUE",
            "CREATE CONSTRAINT cwe_id IF NOT EXISTS FOR (c:CWE) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT cve_id IF NOT EXISTS FOR (v:CVE) REQUIRE v.id IS UNIQUE",
            "CREATE CONSTRAINT language_name IF NOT EXISTS FOR (l:Language) REQUIRE l.name IS UNIQUE",
            "CREATE CONSTRAINT attack_vector_name IF NOT EXISTS FOR (a:AttackVector) REQUIRE a.name IS UNIQUE",
        ]
        for q in constraints:
            self.run_query(q)
        log.info("Constraints ready.")

    # ── Build reference nodes (small, fast) ──────────────────────────────────
    def build_languages(self, conn):
        log.info("Building Language nodes ...")
        rows = conn.execute(
            "SELECT DISTINCT language FROM rag_index_final WHERE language IS NOT NULL"
        ).fetchall()
        langs = [r[0] for r in rows]
        self.run_query(
            "UNWIND $langs AS name MERGE (l:Language {name: name})",
            {"langs": langs},
        )
        log.info("  → %d Language nodes", len(langs))

    def build_attack_vectors(self, conn):
        log.info("Building AttackVector nodes ...")
        rows = conn.execute(
            "SELECT DISTINCT attack_vector FROM rag_index_final "
            "WHERE attack_vector IS NOT NULL"
        ).fetchall()
        vectors = [r[0] for r in rows]
        self.run_query(
            "UNWIND $vectors AS name MERGE (a:AttackVector {name: name})",
            {"vectors": vectors},
        )
        log.info("  → %d AttackVector nodes", len(vectors))

    def build_cwes(self, conn):
        log.info("Building CWE nodes ...")
        rows = conn.execute(
            "SELECT DISTINCT cwe FROM rag_index_final WHERE cwe IS NOT NULL"
        ).fetchall()
        cwes = [r[0] for r in rows]
        # Include a catch-all node for samples with NULL CWE
        cwes.append("CWE-UNKNOWN")

        batch = [{"id": c, "name": c} for c in cwes]
        self.run_query(
            "UNWIND $batch AS row "
            "MERGE (c:CWE {id: row.id}) SET c.name = row.name",
            {"batch": batch},
        )
        log.info("  → %d CWE nodes (including CWE-UNKNOWN)", len(cwes))

    def build_cves(self, conn):
        log.info("Building CVE nodes ...")
        rows = conn.execute(
            "SELECT DISTINCT cve_id, cvss_score, cvss_severity, cve_published "
            "FROM rag_index_final "
            "WHERE cve_id IS NOT NULL"
        ).fetchall()
        log.info("  Found %d unique CVEs", len(rows))

        for i in range(0, len(rows), self.batch_size):
            chunk = rows[i:i + self.batch_size]
            batch = [
                {
                    "id":        r[0],
                    "score":     r[1],
                    "severity":  r[2],
                    "published": r[3],
                }
                for r in chunk
            ]
            self.run_query(
                "UNWIND $batch AS row "
                "MERGE (v:CVE {id: row.id}) "
                "SET v.cvss_score = row.score, "
                "    v.cvss_severity = row.severity, "
                "    v.published = row.published",
                {"batch": batch},
            )
            if (i + self.batch_size) % 10000 == 0 or i + self.batch_size >= len(rows):
                log.info("    batch %d/%d", min(i + self.batch_size, len(rows)), len(rows))

        log.info("  → %d CVE nodes", len(rows))

    # ── Build Sample nodes + all relationships (the heavy lift) ──────────────
    def build_samples_and_edges(self, conn, limit=None):
        log.info("Building Sample nodes and relationships ...")

        count_sql = "SELECT COUNT(*) FROM rag_index_final WHERE code IS NOT NULL AND LENGTH(code) > 10"
        if limit:
            count_sql += f" LIMIT {limit}"
        total = conn.execute(count_sql).fetchone()[0]
        total = min(total, limit) if limit else total
        log.info("  Total samples to insert: %d", total)

        select_sql = (
            "SELECT id, code, is_vulnerable, collection, cwe, cve_id, "
            "       language, attack_vector "
            "FROM rag_index_final "
            "WHERE code IS NOT NULL AND LENGTH(code) > 10"
        )
        if limit:
            select_sql += f" LIMIT {limit}"

        cursor = conn.execute(select_sql)
        processed = 0
        t0 = time.monotonic()

        while True:
            chunk = cursor.fetchmany(self.batch_size)
            if not chunk:
                break

            batch = [
                {
                    "id":             row[0],
                    "code":           row[1] or "",
                    "is_vulnerable":  bool(row[2]),
                    "collection":     row[3] or "",
                    "cwe":            row[4] or "CWE-UNKNOWN",
                    "cve_id":         row[5],
                    "language":       row[6],
                    "attack_vector":  row[7],
                }
                for row in chunk
            ]

            # One Cypher statement creates the Sample and all edges at once
            self.run_query(
                """
                UNWIND $batch AS row

                MERGE (s:Sample {id: row.id})
                SET s.code = row.code,
                    s.is_vulnerable = row.is_vulnerable,
                    s.collection = row.collection

                WITH s, row
                MATCH (c:CWE {id: row.cwe})
                MERGE (s)-[:HAS_CWE]->(c)
                """,
                {"batch": batch},
            )

            # Separate query for CVE edges (only for samples with cve_id)
            cve_batch = [r for r in batch if r["cve_id"] is not None]
            if cve_batch:
                self.run_query(
                    """
                    UNWIND $batch AS row
                    MATCH (s:Sample {id: row.id})
                    MATCH (v:CVE {id: row.cve_id})
                    MERGE (s)-[:HAS_CVE]->(v)
                    """,
                    {"batch": cve_batch},
                )

            # Separate query for language edges (only for samples with language)
            lang_batch = [r for r in batch if r["language"] is not None]
            if lang_batch:
                self.run_query(
                    """
                    UNWIND $batch AS row
                    MATCH (s:Sample {id: row.id})
                    MATCH (l:Language {name: row.language})
                    MERGE (s)-[:WRITTEN_IN]->(l)
                    """,
                    {"batch": lang_batch},
                )

            # Separate query for attack vector edges
            av_batch = [r for r in batch if r["attack_vector"] is not None]
            if av_batch:
                self.run_query(
                    """
                    UNWIND $batch AS row
                    MATCH (s:Sample {id: row.id})
                    MATCH (a:AttackVector {name: row.attack_vector})
                    MERGE (s)-[:HAS_ATTACK_VECTOR]->(a)
                    """,
                    {"batch": av_batch},
                )

            processed += len(chunk)
            if processed % (self.batch_size * 10) == 0 or processed >= total:
                elapsed = time.monotonic() - t0
                rate    = processed / elapsed if elapsed else 0
                eta     = (total - processed) / rate if rate else 0
                log.info(
                    "    %d/%d (%.1f%%)  rate=%.0f/s  elapsed=%.0fs  eta=%.0fs",
                    processed, total, 100 * processed / total, rate, elapsed, eta,
                )

        log.info("  → %d Sample nodes + edges created", processed)

    # ── Verify ───────────────────────────────────────────────────────────────
    def verify(self):
        log.info("=" * 60)
        log.info("Verification")
        log.info("=" * 60)
        stats = self.run_query(
            """
            MATCH (s:Sample) WITH count(s) AS samples
            MATCH (c:CWE) WITH samples, count(c) AS cwes
            MATCH (v:CVE) WITH samples, cwes, count(v) AS cves
            MATCH (l:Language) WITH samples, cwes, cves, count(l) AS langs
            MATCH (a:AttackVector) WITH samples, cwes, cves, langs, count(a) AS vectors
            RETURN samples, cwes, cves, langs, vectors
            """
        )[0]
        log.info("Nodes:")
        log.info("  Samples      : %d", stats["samples"])
        log.info("  CWEs         : %d", stats["cwes"])
        log.info("  CVEs         : %d", stats["cves"])
        log.info("  Languages    : %d", stats["langs"])
        log.info("  AttackVectors: %d", stats["vectors"])

        rels = self.run_query(
            "MATCH ()-[r]->() RETURN type(r) AS rel, count(r) AS n"
        )
        log.info("Relationships:")
        for r in rels:
            log.info("  %-25s: %d", r["rel"], r["n"])
        log.info("=" * 60)

    # ── Entry point ──────────────────────────────────────────────────────────
    def build(self, reset=False, limit=None):
        t0 = time.monotonic()
        log.info("=" * 60)
        log.info("MAF-V Graph Builder")
        log.info("  SQLite: %s", self.sqlite_path)
        log.info("  Neo4j : %s", NEO4J_URI)
        log.info("  Batch : %d", self.batch_size)
        if limit:
            log.info("  LIMIT : %d (test mode)", limit)
        log.info("=" * 60)

        if reset:
            self.reset_graph()
        self.create_indexes()

        conn = sqlite3.connect(self.sqlite_path)
        try:
            # Reference nodes first (small, fast)
            self.build_languages(conn)
            self.build_attack_vectors(conn)
            self.build_cwes(conn)
            self.build_cves(conn)
            # Heavy lift: samples + all edges
            self.build_samples_and_edges(conn, limit=limit)
        finally:
            conn.close()

        self.verify()
        log.info("Total build time: %.1f minutes", (time.monotonic() - t0) / 60)


def main():
    parser = argparse.ArgumentParser(description="Build Neo4j graph from rag_index_final")
    parser.add_argument("--sqlite", default=str(DB_PATH))
    parser.add_argument("--limit",  type=int, default=None,
                        help="Limit samples (for testing)")
    parser.add_argument("--reset",  action="store_true",
                        help="Clear graph before building")
    parser.add_argument("--batch",  type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    builder = GraphBuilder(
        sqlite_path=args.sqlite,
        neo4j_uri=NEO4J_URI,
        neo4j_user=NEO4J_USER,
        neo4j_pass=NEO4J_PASS,
        batch_size=args.batch,
    )
    try:
        builder.build(reset=args.reset, limit=args.limit)
    finally:
        builder.close()


if __name__ == "__main__":
    main()