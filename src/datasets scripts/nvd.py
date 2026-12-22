"""
MAF-V NVD Enrichment Pipeline - DEDUPLICATED VERSION
Fetches each unique CVE once, applies to all matching rows in bulk.
4,024 unique CVEs → ~40 minutes instead of 135 hours.
"""

import sqlite3
import requests
import time
import os
from tqdm import tqdm
from dotenv import load_dotenv

# ============================================================
# CONFIG
# ============================================================
load_dotenv(r'E:\Research Project\Agentic RAG in Code Vulnerabilitly\.env')

API_KEY      = os.getenv('NVD_API_KEY')
DB_PATH      = r'E:\Research Project\Agentic RAG in Code Vulnerabilitly\datasets.db'
NVD_URL      = 'https://services.nvd.nist.gov/rest/json/cves/2.0'
RATE_LIMIT   = 50 if API_KEY else 5
WINDOW_SECS  = 30
BATCH_COMMIT = 100

# ============================================================
# NVD API
# ============================================================
def fetch_nvd(cve_id):
    headers = {'apiKey': API_KEY} if API_KEY else {}
    try:
        r = requests.get(NVD_URL, params={'cveId': cve_id},
                         headers=headers, timeout=15)
        if r.status_code == 200:
            vulns = r.json().get('vulnerabilities', [])
            if not vulns:
                return None
            cve     = vulns[0].get('cve', {})
            metrics = cve.get('metrics', {})

            score = severity = vector = atk_vec = atk_comp = None
            for ver in ['cvssMetricV31', 'cvssMetricV30', 'cvssMetricV2']:
                if ver in metrics and metrics[ver]:
                    d        = metrics[ver][0].get('cvssData', {})
                    score    = d.get('baseScore')
                    vector   = d.get('vectorString')
                    atk_vec  = d.get('attackVector') or d.get('accessVector')
                    atk_comp = d.get('attackComplexity') or d.get('accessComplexity')
                    break

            if score is not None:
                if score == 0:   severity = 'NONE'
                elif score < 4:  severity = 'LOW'
                elif score < 7:  severity = 'MEDIUM'
                elif score < 9:  severity = 'HIGH'
                else:            severity = 'CRITICAL'

            description = None
            for desc in cve.get('descriptions', []):
                if desc.get('lang') == 'en':
                    description = desc.get('value')
                    break

            cwes = []
            for w in cve.get('weaknesses', []):
                for d in w.get('description', []):
                    v = d.get('value', '')
                    if v.startswith('CWE-') and v != 'CWE-noinfo':
                        cwes.append(v)

            published = cve.get('published', '')[:10] or None

            return {
                'cvss_score':        score,
                'cvss_severity':     severity,
                'cvss_vector':       vector,
                'attack_vector':     atk_vec,
                'attack_complexity': atk_comp,
                'description':       description,
                'cwes':              cwes,
                'published':         published,
            }
        elif r.status_code == 429:
            print("\n  Rate limited — sleeping 60s...")
            time.sleep(60)
            return fetch_nvd(cve_id)
        elif r.status_code == 404:
            return None
        else:
            print(f"\n  HTTP {r.status_code} for {cve_id}")
            return None
    except Exception as e:
        print(f"\n  Error {cve_id}: {e}")
        return None

# ============================================================
# RATE LIMITER
# ============================================================
class RateLimiter:
    def __init__(self, limit, window):
        self.limit  = limit
        self.window = window
        self.count  = 0
        self.start  = time.time()

    def wait(self):
        self.count += 1
        if self.count >= self.limit:
            elapsed = time.time() - self.start
            if elapsed < self.window:
                time.sleep(self.window - elapsed + 0.5)
            self.count = 0
            self.start = time.time()

# ============================================================
# SCHEMA CHECK
# ============================================================
def ensure_columns(conn):
    cur = conn.cursor()
    existing = {r[1] for r in cur.execute("PRAGMA table_info(rag_index_final)")}
    for col, typ in [
        ('cvss_score',        'REAL'),
        ('cvss_severity',     'TEXT'),
        ('cvss_vector',       'TEXT'),
        ('attack_vector',     'TEXT'),
        ('attack_complexity', 'TEXT'),
        ('cve_published',     'TEXT'),
        ('nvd_enriched',      'INTEGER DEFAULT 0'),
    ]:
        if col not in existing:
            cur.execute(f"ALTER TABLE rag_index_final ADD COLUMN {col} {typ}")
            print(f"  Added column: {col}")
    conn.commit()

# ============================================================
# STEP 1: Fetch all unique CVEs → cache in memory
# ============================================================
def fetch_all_unique_cves(conn):
    print("\n" + "="*50)
    print("STEP 1: Fetching 4,024 unique CVEs from NVD")
    print("="*50)

    cur = conn.cursor()

    # Get unique CVEs not yet enriched
    cur.execute("""
        SELECT DISTINCT cve_id
        FROM rag_index_final
        WHERE cve_id IS NOT NULL
        AND (nvd_enriched IS NULL OR nvd_enriched = 0)
        ORDER BY cve_id
    """)
    unique_cves = [r[0] for r in cur.fetchall()]
    print(f"  Unique CVEs to fetch: {len(unique_cves):,}")

    est = len(unique_cves) / RATE_LIMIT * WINDOW_SECS / 60
    print(f"  Estimated time: {est:.1f} minutes")

    rl      = RateLimiter(RATE_LIMIT, WINDOW_SECS)
    cache   = {}   # cve_id → NVD data (or None)
    found   = 0
    missing = 0

    with tqdm(total=len(unique_cves), desc="  Fetching CVEs",
              unit="CVEs", ncols=90) as pbar:
        for cve_id in unique_cves:
            rl.wait()
            data = fetch_nvd(cve_id)
            cache[cve_id] = data
            if data:
                found += 1
            else:
                missing += 1
            pbar.update(1)
            pbar.set_postfix(found=found, missing=missing)

    print(f"\n  ✓ Found in NVD: {found:,} | Not found: {missing:,}")
    return cache

# ============================================================
# STEP 2: Bulk apply cached CVE data → rag_index_final
# ============================================================
def apply_to_rag(conn, cache):
    print("\n" + "="*50)
    print("STEP 2: Applying CVE data to rag_index_final")
    print("="*50)

    cur = conn.cursor()
    updated = skipped = 0

    # Group by CVE — one UPDATE per unique CVE covers all matching rows
    with tqdm(total=len(cache), desc="  Updating rag_index_final",
              unit="CVEs", ncols=90) as pbar:
        for i, (cve_id, data) in enumerate(cache.items()):
            if data:
                cur.execute("""
                    UPDATE rag_index_final SET
                        cvss_score        = ?,
                        cvss_severity     = ?,
                        cvss_vector       = ?,
                        attack_vector     = ?,
                        attack_complexity = ?,
                        cve_published     = ?,
                        explanation       = COALESCE(explanation, ?),
                        nvd_enriched      = 1
                    WHERE cve_id = ?
                    AND (nvd_enriched IS NULL OR nvd_enriched = 0)
                """, (
                    data['cvss_score'],
                    data['cvss_severity'],
                    data['cvss_vector'],
                    data['attack_vector'],
                    data['attack_complexity'],
                    data['published'],
                    data['description'],
                    cve_id
                ))
                updated += cur.rowcount
            else:
                cur.execute("""
                    UPDATE rag_index_final SET nvd_enriched = 3
                    WHERE cve_id = ?
                    AND (nvd_enriched IS NULL OR nvd_enriched = 0)
                """, (cve_id,))
                skipped += cur.rowcount

            if (i + 1) % BATCH_COMMIT == 0:
                conn.commit()
            pbar.update(1)

    conn.commit()
    print(f"  ✓ Rows updated: {updated:,} | Rows skipped (CVE not in NVD): {skipped:,}")

# ============================================================
# STEP 3: Fill test set CWE nulls
# ============================================================
def enrich_test_cwe(conn, cache):
    print("\n" + "="*50)
    print("STEP 3: Fill test set CWE nulls (1,762 rows)")
    print("="*50)

    cur = conn.cursor()
    cur.execute("""
        SELECT s.sample_id, r.cve_id
        FROM samples s
        JOIN sample_splits sp ON s.sample_id = sp.sample_id
        JOIN rag_index_final r ON s.code_hash = r.code_hash
        WHERE sp.split_type = 'test'
        AND s.cwe IS NULL
        AND r.cve_id IS NOT NULL
    """)
    rows = cur.fetchall()
    print(f"  Found {len(rows):,} test samples with null CWE")

    if not rows:
        print("  Nothing to do.")
        return

    # Check which CVEs aren't in cache yet (from test set only)
    test_cves = set(r[1] for r in rows) - set(cache.keys())
    if test_cves:
        print(f"  Fetching {len(test_cves)} additional CVEs for test set...")
        rl = RateLimiter(RATE_LIMIT, WINDOW_SECS)
        for cve_id in tqdm(test_cves, desc="  Extra CVEs", ncols=90):
            rl.wait()
            cache[cve_id] = fetch_nvd(cve_id)

    filled = not_found = 0
    for sample_id, cve_id in rows:
        data = cache.get(cve_id)
        if data and data['cwes']:
            cur.execute(
                "UPDATE samples SET cwe = ? WHERE sample_id = ? AND cwe IS NULL",
                (','.join(data['cwes']), sample_id)
            )
            filled += 1
        else:
            not_found += 1

    conn.commit()
    print(f"  ✓ CWE filled: {filled:,} | Not in NVD: {not_found:,}")

# ============================================================
# VERIFICATION
# ============================================================
def verify(conn):
    print("\n" + "="*50)
    print("VERIFICATION")
    print("="*50)
    cur = conn.cursor()

    cur.execute("""
        SELECT
            COUNT(*)                                                                   AS total,
            SUM(CASE WHEN cvss_score  IS NULL THEN 1 ELSE 0 END)                      AS null_cvss,
            SUM(CASE WHEN explanation IS NULL THEN 1 ELSE 0 END)                      AS null_explanation,
            SUM(CASE WHEN nvd_enriched = 1    THEN 1 ELSE 0 END)                      AS nvd_done,
            SUM(CASE WHEN nvd_enriched = 3    THEN 1 ELSE 0 END)                      AS cve_not_found,
            SUM(CASE WHEN cve_id IS NOT NULL
                     AND (nvd_enriched IS NULL OR nvd_enriched=0) THEN 1 ELSE 0 END)  AS still_pending
        FROM rag_index_final
    """)
    r = cur.fetchone()
    print(f"\nrag_index_final ({r[0]:,} rows):")
    print(f"  ✓ nvd_enriched      : {r[3]:,}")
    print(f"  ⚠ cve_not_found     : {r[4]:,}")
    print(f"  ⚠ null_cvss         : {r[1]:,}")
    print(f"  ⚠ null_explanation  : {r[2]:,}")
    print(f"  ⚠ still_pending     : {r[5]:,}")

    cur.execute("""
        SELECT COUNT(*) FROM samples s
        JOIN sample_splits sp ON s.sample_id = sp.sample_id
        WHERE sp.split_type = 'test' AND s.cwe IS NULL
    """)
    r = cur.fetchone()[0]
    print(f"\nTest set null_cwe   : {r:,}")
    print(f"  {'✓ All filled!' if r == 0 else '⚠ Still has nulls'}")

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("MAF-V NVD Enrichment — DEDUPLICATED VERSION")
    print("="*50)

    if not API_KEY:
        print("⚠  NVD_API_KEY not in .env — rate limited to 5 req/30s")
    else:
        print(f"✓  API key loaded — {RATE_LIMIT} req/{WINDOW_SECS}s")

    conn = sqlite3.connect(DB_PATH, timeout=120)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA cache_size=50000")

    ensure_columns(conn)

    t0    = time.time()
    cache = fetch_all_unique_cves(conn)   # ~40 min: 4,024 API calls
    apply_to_rag(conn, cache)              # ~seconds: 4,024 bulk UPDATEs
    enrich_test_cwe(conn, cache)           # reuses cache, no extra API calls
    verify(conn)
    conn.close()

    total = time.time() - t0
    print(f"\n✓ Done. Total: {total:.0f}s ({total/60:.1f} min)")