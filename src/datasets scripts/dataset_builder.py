"""
Dataset Builder - Convert CSV datasets to SQLite database
Handles deduplication, metadata tracking, and efficient storage
"""

import sqlite3
import pandas as pd
import hashlib
from pathlib import Path
from datetime import datetime
import json

class DatasetBuilder:
        def populate_patch_diffs(self):
            """Populate the RAG index table with patch diffs (collection C) from BigVul and CleanVul."""
            print("\n" + "="*70)
            print("ADDING PATCH DIFFS TO RAG INDEX (Collection C)")
            print("="*70)
            # BigVul
            bigvul_id = self.cursor.execute("SELECT source_id FROM dataset_sources WHERE name='bigvul'").fetchone()
            if bigvul_id:
                bigvul_id = bigvul_id[0]
                bigvul_samples = self.cursor.execute("SELECT code, metadata, cwe, code_hash FROM samples WHERE source_id=?", (bigvul_id,)).fetchall()
                for code, metadata, cwe, code_hash in bigvul_samples:
                    meta = json.loads(metadata) if metadata else {}
                    code_fixed = meta.get('func_after')
                    if code_fixed:
                        self.cursor.execute('''
                            INSERT OR IGNORE INTO rag_index (collection, code, code_fixed, is_vulnerable, cwe, source, metadata, code_hash)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ''', ("C", code, code_fixed, 1, cwe, 'bigvul', metadata, code_hash))
            # CleanVul
            cleanvul_id = self.cursor.execute("SELECT source_id FROM dataset_sources WHERE name='cleanvul'").fetchone()
            if cleanvul_id:
                cleanvul_id = cleanvul_id[0]
                cleanvul_samples = self.cursor.execute("SELECT code, metadata, cwe, code_hash FROM samples WHERE source_id=?", (cleanvul_id,)).fetchall()
                for code, metadata, cwe, code_hash in cleanvul_samples:
                    meta = json.loads(metadata) if metadata else {}
                    code_fixed = meta.get('func_after')
                    if code_fixed:
                        self.cursor.execute('''
                            INSERT OR IGNORE INTO rag_index (collection, code, code_fixed, is_vulnerable, cwe, source, metadata, code_hash)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ''', ("C", code, code_fixed, 1, cwe, 'cleanvul', metadata, code_hash))
            self.conn.commit()
            print("✅ Patch diffs added to RAG index.")

        def populate_cwe_docs(self, cwe_dict=None):
            """Populate the RAG index table with CWE docs (collection D). Optionally takes a dict of CWE explanations."""
            print("\n" + "="*70)
            print("ADDING CWE DOCS TO RAG INDEX (Collection D)")
            print("="*70)
            # Find all unique CWE IDs in samples
            cwe_rows = self.cursor.execute("SELECT DISTINCT cwe FROM samples WHERE cwe IS NOT NULL AND cwe != ''").fetchall()
            for (cwe_str,) in cwe_rows:
                if not cwe_str:
                    continue
                # Handle both single and list cwe formats
                try:
                    cwe_list = json.loads(cwe_str.replace("'", '"')) if cwe_str.startswith('[') else [cwe_str]
                except Exception:
                    cwe_list = [cwe_str]
                for cwe in cwe_list:
                    explanation = None
                    if cwe_dict and cwe in cwe_dict:
                        explanation = cwe_dict[cwe]
                    self.cursor.execute('''
                        INSERT OR IGNORE INTO rag_index (collection, cwe, explanation, source)
                        VALUES (?, ?, ?, ?)
                    ''', ("D", cwe, explanation, 'CWE'))
            self.conn.commit()
            print("✅ CWE docs added to RAG index.")
    def populate_rag_index(self):
        """Populate the RAG index table from samples for collections A (vulnerable) and B (non-vulnerable)."""
        print("\n" + "="*70)
        print("POPULATING RAG INDEX TABLE")
        print("="*70)
        # Collection A: Vulnerable samples
        vulnerable_samples = self.cursor.execute("SELECT code, target, cwe, sample_id, code_hash, source_id, metadata FROM samples WHERE target=1").fetchall()
        for code, target, cwe, sample_id, code_hash, source_id, metadata in vulnerable_samples:
            self.cursor.execute('''
                INSERT OR IGNORE INTO rag_index (collection, code, is_vulnerable, cwe, source, metadata, code_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', ("A", code, 1, cwe, str(source_id), metadata, code_hash))
        print(f"  Collection A (vulnerable): {len(vulnerable_samples)} samples added.")

        # Collection B: Non-vulnerable samples
        non_vuln_samples = self.cursor.execute("SELECT code, target, cwe, sample_id, code_hash, source_id, metadata FROM samples WHERE target=0").fetchall()
        for code, target, cwe, sample_id, code_hash, source_id, metadata in non_vuln_samples:
            self.cursor.execute('''
                INSERT OR IGNORE INTO rag_index (collection, code, is_vulnerable, cwe, source, metadata, code_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', ("B", code, 0, cwe, str(source_id), metadata, code_hash))
        print(f"  Collection B (non-vulnerable): {len(non_vuln_samples)} samples added.")

        self.conn.commit()
        print("✅ RAG index table populated for collections A and B.")

    def retro_tag_sample_sources(self):
        """Retroactively tag all samples with all datasets they appear in, using code hash."""
        print("\n" + "="*70)
        print("RETROACTIVE TAGGING OF SAMPLE SOURCES")
        print("="*70)
        # Get all datasets
        datasets = self.cursor.execute("SELECT source_id, name FROM dataset_sources").fetchall()
        for source_id, name in datasets:
            print(f"Processing dataset: {name}")
            csv_path = self.datasets_dir / f"{name}.csv"
            if not csv_path.exists():
                print(f"  CSV not found: {csv_path}")
                continue
            df = pd.read_csv(csv_path)
            for idx, row in df.iterrows():
                # Determine code column
                code = None
                if name == 'diversevul':
                    code = str(row.get('func', ''))
                elif name == 'crossvul':
                    code = str(row.get('vulnerable_code', ''))
                elif name == 'bigvul':
                    code = str(row.get('func_before', ''))
                elif name == 'cleanvul':
                    code = str(row.get('func_before', ''))
                if not code or pd.isna(code):
                    continue
                code_hash = self._compute_hash(code)
                # Find sample_id
                res = self.cursor.execute("SELECT sample_id FROM samples WHERE code_hash=?", (code_hash,)).fetchone()
                if not res:
                    continue
                sample_id = res[0]
                # Insert into sample_sources if not exists
                self.cursor.execute('''
                    INSERT OR IGNORE INTO sample_sources (sample_id, source_id) VALUES (?, ?)
                ''', (sample_id, source_id))
            self.conn.commit()
            print(f"  Done: {name}")
        print("✅ Retroactive tagging complete.")
    """
    Build SQLite database from downloaded vulnerability datasets.
    Handles deduplication and metadata tracking.
    """
    
    def __init__(self, db_path: str = "datasets.db", datasets_dir: str = "datasets"):
        self.db_path = Path(db_path)
        self.datasets_dir = Path(datasets_dir)
        self.conn = None
        self.cursor = None
        
    def connect(self):
        """Create database connection and initialize schema."""
        self.conn = sqlite3.connect(self.db_path)
        self.cursor = self.conn.cursor()
        self._create_schema()
        
    def _create_schema(self):
        """Create database schema for storing datasets."""

        # Table 6: RAG index table for multi-collection support
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS rag_index (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            collection TEXT, -- 'A', 'B', 'C', 'D', 'E'
            code TEXT,
            code_fixed TEXT, -- for diffs (C)
            diff TEXT,       -- for diffs (C)
            is_vulnerable INTEGER,
            cwe TEXT,
            explanation TEXT,
            source TEXT,
            metadata TEXT,
            code_hash TEXT,
            UNIQUE(collection, code_hash)
        )
        ''')

        # Table 1: Dataset metadata
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS dataset_sources (
            source_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            total_samples INTEGER,
            description TEXT,
            source_path TEXT,
            loaded_at TIMESTAMP,
            metadata TEXT
        )
        ''')
        
        # Table 2: All samples (deduplicated)
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS samples (
            sample_id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id INTEGER,
            code_hash TEXT UNIQUE NOT NULL,
            code TEXT,
            target INTEGER,
            cwe TEXT,
            project TEXT,
            commit_id TEXT,
            language TEXT,
            metadata TEXT,
            FOREIGN KEY (source_id) REFERENCES dataset_sources(source_id)
        )
        ''')
        
        # Table 3: Sample splits (for train/test/RAG)
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS sample_splits (
            split_id INTEGER PRIMARY KEY AUTOINCREMENT,
            sample_id INTEGER,
            split_type TEXT,
            fold_number INTEGER,
            FOREIGN KEY (sample_id) REFERENCES samples(sample_id)
        )
        ''')

        # Table 4: Many-to-many mapping between samples and dataset_sources
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS sample_sources (
            sample_id INTEGER,
            source_id INTEGER,
            PRIMARY KEY (sample_id, source_id),
            FOREIGN KEY (sample_id) REFERENCES samples(sample_id),
            FOREIGN KEY (source_id) REFERENCES dataset_sources(source_id)
        )
        ''')

        # Table 5: Dataset statistics
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS dataset_stats (
            stat_id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id INTEGER,
            stat_name TEXT,
            stat_value TEXT,
            computed_at TIMESTAMP,
            FOREIGN KEY (source_id) REFERENCES dataset_sources(source_id)
        )
        ''')

        # Create indexes for faster queries
        self.cursor.execute('CREATE INDEX IF NOT EXISTS idx_code_hash ON samples(code_hash)')
        self.cursor.execute('CREATE INDEX IF NOT EXISTS idx_source ON samples(source_id)')
        self.cursor.execute('CREATE INDEX IF NOT EXISTS idx_target ON samples(target)')
        self.cursor.execute('CREATE INDEX IF NOT EXISTS idx_split ON sample_splits(split_type)')

        self.conn.commit()
        print("✅ Database schema created")
        
    def _compute_hash(self, code: str) -> str:
        """Compute SHA-256 hash of code for deduplication."""
        return hashlib.sha256(code.encode('utf-8')).hexdigest()
    
    def load_diversevul(self):
        """Load DiverseVul dataset."""
        print("\n" + "="*70)
        print("LOADING DIVERSEVUL")
        print("="*70)
        
        df = pd.read_csv(self.datasets_dir / "diversevul.csv")
        
        # Register source
        self.cursor.execute('''
        INSERT OR IGNORE INTO dataset_sources (name, total_samples, description, source_path, loaded_at)
        VALUES (?, ?, ?, ?, ?)
        ''', ('diversevul', len(df), 'Diverse vulnerability dataset with 626 CWE patterns',
              'datasets/diversevul.csv', datetime.now()))
        
        source_id = self.cursor.lastrowid or self.cursor.execute(
            "SELECT source_id FROM dataset_sources WHERE name='diversevul'"
        ).fetchone()[0]
        
        # Load samples with deduplication
        loaded = 0
        duplicates = 0
        
        for idx, row in df.iterrows():
            code = str(row.get('func', ''))
            if not code or pd.isna(code):
                continue
                
            code_hash = self._compute_hash(code)
            
            metadata = {
                'hash': row.get('hash'),
                'size': row.get('size'),
                'message': row.get('message'),
                'split_origin': row.get('split_origin')
            }
            
            try:
                self.cursor.execute('''
                INSERT INTO samples (source_id, code_hash, code, target, cwe, project, commit_id, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ''', (source_id, code_hash, code, row.get('target'), 
                      str(row.get('cwe')), row.get('project'), 
                      row.get('commit_id'), json.dumps(metadata)))
                loaded += 1
            except sqlite3.IntegrityError:
                duplicates += 1
            
            if (idx + 1) % 10000 == 0:
                self.conn.commit()
                print(f"  Processed {idx + 1:,} / {len(df):,} samples...")
        
        self.conn.commit()
        print(f"✅ DiverseVul: {loaded:,} unique samples loaded, {duplicates:,} duplicates skipped")
        
    def load_crossvul(self):
        """Load CrossVul dataset."""
        print("\n" + "="*70)
        print("LOADING CROSSVUL")
        print("="*70)
        
        df = pd.read_csv(self.datasets_dir / "crossvul.csv")
        
        # Register source
        self.cursor.execute('''
        INSERT OR IGNORE INTO dataset_sources (name, total_samples, description, source_path, loaded_at)
        VALUES (?, ?, ?, ?, ?)
        ''', ('crossvul', len(df), 'Cross-language vulnerability dataset with 21 languages',
              'datasets/crossvul.csv', datetime.now()))
        
        source_id = self.cursor.lastrowid or self.cursor.execute(
            "SELECT source_id FROM dataset_sources WHERE name='crossvul'"
        ).fetchone()[0]
        
        loaded = 0
        duplicates = 0
        
        for idx, row in df.iterrows():
            # Use vulnerable_code as main code
            code = str(row.get('vulnerable_code', ''))
            if not code or pd.isna(code):
                continue
                
            code_hash = self._compute_hash(code)
            
            metadata = {
                'cwe_description': row.get('cwe_description'),
                'fixed_code': row.get('fixed_code'),
                'file_pair_id': row.get('file_pair_id'),
                'source': row.get('source'),
                'language_dir': row.get('language_dir'),
                'split_origin': row.get('split_origin')
            }
            
            try:
                self.cursor.execute('''
                INSERT INTO samples (source_id, code_hash, code, target, cwe, language, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (source_id, code_hash, code, 1,  # All are vulnerable in CrossVul
                      row.get('cwe_id'), row.get('language'), json.dumps(metadata)))
                loaded += 1
            except sqlite3.IntegrityError:
                duplicates += 1
            
            if (idx + 1) % 1000 == 0:
                self.conn.commit()
                print(f"  Processed {idx + 1:,} / {len(df):,} samples...")
        
        self.conn.commit()
        print(f"✅ CrossVul: {loaded:,} unique samples loaded, {duplicates:,} duplicates skipped")
        
    def load_bigvul(self):
        """Load BigVul dataset."""
        print("\n" + "="*70)
        print("LOADING BIGVUL")
        print("="*70)
        
        df = pd.read_csv(self.datasets_dir / "bigvul.csv")
        
        # Register source
        self.cursor.execute('''
        INSERT OR IGNORE INTO dataset_sources (name, total_samples, description, source_path, loaded_at)
        VALUES (?, ?, ?, ?, ?)
        ''', ('bigvul', len(df), 'Large-scale C/C++ vulnerability dataset from MSR 2020',
              'datasets/bigvul.csv', datetime.now()))
        
        source_id = self.cursor.lastrowid or self.cursor.execute(
            "SELECT source_id FROM dataset_sources WHERE name='bigvul'"
        ).fetchone()[0]
        
        loaded = 0
        duplicates = 0
        
        for idx, row in df.iterrows():
            # Use func_before (vulnerable version)
            code = str(row.get('func_before', ''))
            if not code or pd.isna(code):
                continue
                
            code_hash = self._compute_hash(code)
            
            metadata = {
                'CVE_ID': row.get('CVE ID'),
                'CVE_Page': row.get('CVE Page'),
                'codeLink': row.get('codeLink'),
                'commit_message': row.get('commit_message'),
                'func_after': row.get('func_after'),
                'split_origin': row.get('split_origin')
            }
            
            try:
                self.cursor.execute('''
                INSERT INTO samples (source_id, code_hash, code, target, cwe, project, commit_id, language, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (source_id, code_hash, code, row.get('vul'),
                      row.get('CWE ID'), row.get('project'), 
                      row.get('commit_id'), row.get('lang'), json.dumps(metadata)))
                loaded += 1
            except sqlite3.IntegrityError:
                duplicates += 1
            
            if (idx + 1) % 10000 == 0:
                self.conn.commit()
                print(f"  Processed {idx + 1:,} / {len(df):,} samples...")
        
        self.conn.commit()
        print(f"✅ BigVul: {loaded:,} unique samples loaded, {duplicates:,} duplicates skipped")
        
    def load_cleanvul(self):
        """Load CleanVul dataset."""
        print("\n" + "="*70)
        print("LOADING CLEANVUL")
        print("="*70)
        
        df = pd.read_csv(self.datasets_dir / "cleanvul.csv")
        
        # Register source
        self.cursor.execute('''
        INSERT OR IGNORE INTO dataset_sources (name, total_samples, description, source_path, loaded_at)
        VALUES (?, ?, ?, ?, ?)
        ''', ('cleanvul', len(df), 'High-quality dataset with 97.3% correctness, 134 CWE types',
              'datasets/cleanvul.csv', datetime.now()))
        
        source_id = self.cursor.lastrowid or self.cursor.execute(
            "SELECT source_id FROM dataset_sources WHERE name='cleanvul'"
        ).fetchone()[0]
        
        loaded = 0
        duplicates = 0
        
        for idx, row in df.iterrows():
            code = str(row.get('func_before', ''))
            if not code or pd.isna(code):
                continue
                
            code_hash = self._compute_hash(code)
            
            metadata = {
                'func_after': row.get('func_after'),
                'commit_msg': row.get('commit_msg'),
                'commit_url': row.get('commit_url'),
                'cve_id': row.get('cve_id'),
                'file_name': row.get('file_name'),
                'vulnerability_score': row.get('vulnerability_score'),
                'extension': row.get('extension'),
                'is_test': row.get('is_test'),
                'date': row.get('date'),
                'split_origin': row.get('split_origin')
            }
            
            # Use vulnerability_score as target (score > 0 means vulnerable)
            vuln_score = row.get('vulnerability_score', 0)
            target = 1 if vuln_score > 0 else 0
            
            try:
                self.cursor.execute('''
                INSERT INTO samples (source_id, code_hash, code, target, cwe, metadata)
                VALUES (?, ?, ?, ?, ?, ?)
                ''', (source_id, code_hash, code, target,
                      row.get('cwe_id'), json.dumps(metadata)))
                loaded += 1
            except sqlite3.IntegrityError:
                duplicates += 1
            
            if (idx + 1) % 5000 == 0:
                self.conn.commit()
                print(f"  Processed {idx + 1:,} / {len(df):,} samples...")
        
        self.conn.commit()
        print(f"✅ CleanVul: {loaded:,} unique samples loaded, {duplicates:,} duplicates skipped")
        
    def compute_statistics(self):
        """Compute and store dataset statistics."""
        print("\n" + "="*70)
        print("COMPUTING STATISTICS")
        print("="*70)
        
        # Total unique samples
        total = self.cursor.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
        print(f"\n📊 Total unique samples: {total:,}")
        
        # Per-source statistics
        sources = self.cursor.execute("SELECT source_id, name FROM dataset_sources").fetchall()
        
        for source_id, name in sources:
            count = self.cursor.execute(
                "SELECT COUNT(*) FROM samples WHERE source_id=?", (source_id,)
            ).fetchone()[0]
            
            vuln_count = self.cursor.execute(
                "SELECT COUNT(*) FROM samples WHERE source_id=? AND target=1", (source_id,)
            ).fetchone()[0]
            
            safe_count = count - vuln_count
            
            print(f"\n{name}:")
            print(f"  Total: {count:,}")
            print(f"  Vulnerable: {vuln_count:,} ({vuln_count/count*100:.2f}%)")
            print(f"  Safe: {safe_count:,} ({safe_count/count*100:.2f}%)")
            
            # Store stats
            self.cursor.execute('''
            INSERT INTO dataset_stats (source_id, stat_name, stat_value, computed_at)
            VALUES (?, ?, ?, ?)
            ''', (source_id, 'total_samples', str(count), datetime.now()))
            
            self.cursor.execute('''
            INSERT INTO dataset_stats (source_id, stat_name, stat_value, computed_at)
            VALUES (?, ?, ?, ?)
            ''', (source_id, 'vulnerable_samples', str(vuln_count), datetime.now()))
        
        self.conn.commit()
        
    def build_all(self):
        """Load all datasets into SQLite database."""
        print("="*70)
        print("DATASET BUILDER - CONVERTING CSV TO SQLITE")
        print("="*70)
        
        self.connect()
        
        # Load each dataset
        self.load_diversevul()
        self.load_crossvul()
        self.load_bigvul()
        self.load_cleanvul()
        
        # Compute statistics
        self.compute_statistics()
        
        print("\n" + "="*70)
        print("✅ ALL DATASETS LOADED SUCCESSFULLY")
        print(f"📁 Database saved to: {self.db_path.absolute()}")
        print("="*70)
        
    def close(self):
        """Close database connection."""
        if self.conn:
            self.conn.close()
            print("Database connection closed")


if __name__ == "__main__":
    builder = DatasetBuilder()
    try:
        builder.build_all()
        builder.retro_tag_sample_sources()
        builder.populate_rag_index()
        builder.populate_patch_diffs()
        builder.populate_cwe_docs()
    finally:
        builder.close()
