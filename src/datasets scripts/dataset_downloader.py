"""
Dataset Downloader for Vulnerability Detection
Downloads BigVul, DiverseVul, CrossVul, and CleanVul from multiple sources

Priority: Hugging Face > GitHub > Zenodo > Kaggle
"""

import os
import json
from pathlib import Path
from typing import Optional, Dict, List
import pandas as pd

try:
    from datasets import load_dataset
    DATASETS_AVAILABLE = True
except ImportError:
    DATASETS_AVAILABLE = False
    print("⚠️  'datasets' library not installed. Run: pip install datasets")

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False
    print("⚠️  'requests' library not installed. Run: pip install requests")


class DatasetDownloader:
    """
    Downloads vulnerability detection datasets from multiple sources.
    
    Supported datasets:
    1. DiverseVul - https://huggingface.co/datasets/bstee615/diversevul
    2. CrossVul - https://huggingface.co/datasets/hitoshura25/crossvul  
    3. BigVul - https://huggingface.co/datasets/bstee615/bigvul
    4. CleanVul - https://github.com/yikun-li/CleanVul
    """
    
    DATASET_CONFIGS = {
        "diversevul": {
            "huggingface": "bstee615/diversevul",
            "github": "https://github.com/wagner-group/diversevul",
            "description": "Diverse vulnerability dataset with multiple CWE types"
        },
        "crossvul": {
            "huggingface": "hitoshura25/crossvul",
            "zenodo": "https://zenodo.org/records/4734050",
            "description": "Cross-language vulnerability detection dataset"
        },
        "bigvul": {
            "huggingface": "bstee615/bigvul",
            "kaggle": "kaggler10240/msr-data",
            "description": "Large-scale C/C++ vulnerability dataset from MSR 2020"
        },
        "cleanvul": {
            "github": "https://github.com/yikun-li/CleanVul",
            "description": "Cleaned and deduplicated vulnerability dataset"
        }
    }
    
    def __init__(self, output_dir: str = "datasets"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.download_log = self.output_dir / "download_log.json"
        self.log = self._load_log()
    
    def _load_log(self) -> Dict:
        """Load download log to track what's been downloaded."""
        if self.download_log.exists():
            with open(self.download_log, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_log(self):
        """Save download log."""
        with open(self.download_log, 'w') as f:
            json.dump(self.log, f, indent=2)
    
    def download_from_huggingface(
        self, 
        dataset_name: str, 
        hf_path: str,
        split: Optional[str] = None
    ) -> Optional[Path]:
        """
        Download dataset from Hugging Face.
        
        Args:
            dataset_name: Local name (e.g., "bigvul")
            hf_path: Hugging Face dataset path (e.g., "bstee615/bigvul")
            split: Specific split to download (None = all splits)
        
        Returns:
            Path to saved dataset or None if failed
        """
        if not DATASETS_AVAILABLE:
            print(f"❌ Cannot download {dataset_name}: 'datasets' library not installed")
            return None
        
        print(f"📥 Downloading {dataset_name} from Hugging Face...")
        print(f"   Source: {hf_path}")
        
        try:
            # Load dataset
            dataset = load_dataset(hf_path, split=split)
            
            # Convert to pandas for easier manipulation
            if split:
                df = dataset.to_pandas()
            else:
                # If multiple splits, combine them or save separately
                if hasattr(dataset, 'keys'):
                    print(f"   Found splits: {list(dataset.keys())}")
                    # Combine all splits
                    dfs = []
                    for split_name in dataset.keys():
                        split_df = dataset[split_name].to_pandas()
                        split_df['split_origin'] = split_name
                        dfs.append(split_df)
                    df = pd.concat(dfs, ignore_index=True)
                else:
                    df = dataset.to_pandas()
            
            # Save as parquet (efficient) and CSV (readable)
            output_parquet = self.output_dir / f"{dataset_name}.parquet"
            output_csv = self.output_dir / f"{dataset_name}.csv"
            
            df.to_parquet(output_parquet, index=False)
            df.to_csv(output_csv, index=False)
            
            # Log download
            self.log[dataset_name] = {
                "source": "huggingface",
                "path": hf_path,
                "rows": len(df),
                "columns": list(df.columns),
                "output_parquet": str(output_parquet),
                "output_csv": str(output_csv)
            }
            self._save_log()
            
            print(f"✅ {dataset_name} downloaded: {len(df)} samples")
            print(f"   Saved to: {output_parquet} and {output_csv}")
            print(f"   Columns: {list(df.columns)}")
            
            return output_parquet
        
        except Exception as e:
            print(f"❌ Failed to download {dataset_name}: {str(e)}")
            return None
    
    def download_diversevul(self) -> Optional[Path]:
        """Download DiverseVul dataset."""
        return self.download_from_huggingface(
            "diversevul",
            self.DATASET_CONFIGS["diversevul"]["huggingface"]
        )
    
    def download_crossvul(self) -> Optional[Path]:
        """Download CrossVul dataset."""
        return self.download_from_huggingface(
            "crossvul",
            self.DATASET_CONFIGS["crossvul"]["huggingface"]
        )
    
    def download_from_github(
        self,
        dataset_name: str,
        repo_url: str,
        file_paths: List[str]
    ) -> Optional[Path]:
        """
        Download dataset files directly from GitHub repository.
        
        Args:
            dataset_name: Local name (e.g., "bigvul")
            repo_url: GitHub repository URL
            file_paths: List of file paths to download from the repo
        
        Returns:
            Path to saved dataset or None if failed
        """
        if not REQUESTS_AVAILABLE:
            print(f"❌ Cannot download {dataset_name}: 'requests' library not installed")
            return None
        
        print(f"📥 Downloading {dataset_name} from GitHub...")
        print(f"   Source: {repo_url}")
        
        try:
            import requests
            
            # Convert GitHub URL to raw content URL
            if "github.com" in repo_url:
                # Extract owner/repo from URL
                parts = repo_url.replace("https://github.com/", "").split("/")
                owner = parts[0]
                repo = parts[1]
                
                all_data = []
                for file_path in file_paths:
                    raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/main/{file_path}"
                    print(f"   Downloading: {file_path}")
                    
                    response = requests.get(raw_url)
                    if response.status_code == 404:
                        # Try master branch instead
                        raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/master/{file_path}"
                        response = requests.get(raw_url)
                    
                    if response.status_code == 200:
                        # Determine file type and read accordingly
                        if file_path.endswith('.csv'):
                            from io import StringIO
                            df = pd.read_csv(StringIO(response.text))
                            all_data.append(df)
                        elif file_path.endswith('.json') or file_path.endswith('.jsonl'):
                            import json
                            if file_path.endswith('.jsonl'):
                                # JSON Lines format
                                lines = response.text.strip().split('\n')
                                data = [json.loads(line) for line in lines if line]
                                df = pd.DataFrame(data)
                            else:
                                data = json.loads(response.text)
                                df = pd.DataFrame(data)
                            all_data.append(df)
                        print(f"   ✅ Downloaded: {len(df)} rows")
                    else:
                        print(f"   ❌ Failed to download {file_path}: HTTP {response.status_code}")
                
                if not all_data:
                    print(f"❌ No data downloaded for {dataset_name}")
                    return None
                
                # Combine all dataframes
                df = pd.concat(all_data, ignore_index=True) if len(all_data) > 1 else all_data[0]
                
                # Save as parquet and CSV
                output_parquet = self.output_dir / f"{dataset_name}.parquet"
                output_csv = self.output_dir / f"{dataset_name}.csv"
                
                df.to_parquet(output_parquet, index=False)
                df.to_csv(output_csv, index=False)
                
                # Log download
                self.log[dataset_name] = {
                    "source": "github",
                    "path": repo_url,
                    "rows": len(df),
                    "columns": list(df.columns),
                    "output_parquet": str(output_parquet),
                    "output_csv": str(output_csv)
                }
                self._save_log()
                
                print(f"✅ {dataset_name} downloaded: {len(df)} samples")
                print(f"   Saved to: {output_parquet} and {output_csv}")
                print(f"   Columns: {list(df.columns)}")
                
                return output_parquet
        
        except Exception as e:
            print(f"❌ Failed to download {dataset_name}: {str(e)}")
            return None
    
    def download_bigvul(self) -> Optional[Path]:
        """
        Download BigVul dataset.
        Tries Hugging Face first (most reliable), falls back to GitHub.
        """
        # Try Hugging Face first (most reliable)
        print(f"📥 Attempting to download BigVul from Hugging Face...")
        result = self.download_from_huggingface(
            "bigvul",
            self.DATASET_CONFIGS["bigvul"]["huggingface"]
        )
        
        if result:
            return result
        
        # Fallback to GitHub if HF fails
        print(f"📥 Hugging Face failed, trying GitHub...")
        print(f"   Note: GitHub repo structure may require manual inspection")
        print(f"   Repository: https://github.com/ZeoVan/MSR_20_Code_vulnerability_CSV_Dataset")
        print(f"   Please check the repo for correct file paths")
        return None
    
    def download_cleanvul(self) -> Optional[Path]:
        """
        Download CleanVul dataset.
        
        Note: CleanVul repository may not have pre-processed CSV files.
        The repo focuses on cleaning methodology rather than providing a ready dataset.
        You may need to:
        1. Clone the repo manually
        2. Run their cleaning scripts on existing datasets
        3. Or skip CleanVul and use BigVul/DiverseVul which are already cleaned
        """
        print(f"📥 Attempting to download CleanVul from GitHub...")
        
        # Try common paths
        possible_paths = [
            "data/cleanvul.csv",
            "datasets/cleanvul.csv", 
            "cleanvul.csv",
            "data/cleaned_data.csv"
        ]
        
        for path in possible_paths:
            result = self.download_from_github(
                "cleanvul",
                "https://github.com/yikun-li/CleanVul",
                [path]
            )
            if result:
                return result
        
        print(f"\n⚠️  CleanVul not found in expected locations.")
        print(f"   Repository: https://github.com/yikun-li/CleanVul")
        print(f"   This repo may provide cleaning tools rather than pre-processed data.")
        print(f"   Recommendation: Use BigVul + DiverseVul (already downloaded) instead.")
        return None
    
    def download_all(self, include_cleanvul: bool = False) -> Dict[str, Optional[Path]]:
        """
        Download all datasets.
        
        Args:
            include_cleanvul: Whether to attempt CleanVul (requires manual step)
        
        Returns:
            Dictionary mapping dataset names to output paths
        """
        results = {}
        
        print("="*60)
        print("📦 DOWNLOADING VULNERABILITY DATASETS")
        print("="*60)
        
        # Download from Hugging Face (easiest)
        results['diversevul'] = self.download_diversevul()
        results['crossvul'] = self.download_crossvul()
        results['bigvul'] = self.download_bigvul()
        
        if include_cleanvul:
            results['cleanvul'] = self.download_cleanvul()
        
        print("\n" + "="*60)
        print("📊 DOWNLOAD SUMMARY")
        print("="*60)
        
        for name, path in results.items():
            if path:
                print(f"✅ {name}: {path}")
            else:
                print(f"❌ {name}: Failed or requires manual download")
        
        print(f"\n📁 All datasets saved to: {self.output_dir.absolute()}")
        print(f"📋 Download log: {self.download_log}")
        
        return results
    
    def get_dataset_info(self) -> pd.DataFrame:
        """
        Get summary information about downloaded datasets.
        
        Returns:
            DataFrame with dataset statistics
        """
        if not self.log:
            print("No datasets downloaded yet.")
            return pd.DataFrame()
        
        info = []
        for name, details in self.log.items():
            info.append({
                'Dataset': name,
                'Source': details.get('source', 'unknown'),
                'Samples': details.get('rows', 0),
                'Columns': len(details.get('columns', [])),
                'File': Path(details.get('output_parquet', '')).name
            })
        
        return pd.DataFrame(info)
    
    def inspect_dataset(self, dataset_name: str, n_rows: int = 5):
        """
        Inspect a downloaded dataset.
        
        Args:
            dataset_name: Name of dataset to inspect
            n_rows: Number of rows to display
        """
        if dataset_name not in self.log:
            print(f"❌ {dataset_name} not found in download log")
            return
        
        parquet_path = self.log[dataset_name].get('output_parquet')
        if not parquet_path or not Path(parquet_path).exists():
            print(f"❌ File not found: {parquet_path}")
            return
        
        df = pd.read_parquet(parquet_path)
        
        print(f"\n{'='*60}")
        print(f"📊 {dataset_name.upper()} INSPECTION")
        print(f"{'='*60}")
        print(f"Shape: {df.shape}")
        print(f"\nColumns: {list(df.columns)}")
        print(f"\nFirst {n_rows} rows:")
        print(df.head(n_rows))
        print(f"\nData types:")
        print(df.dtypes)
        
        # Check for vulnerability labels
        label_cols = [col for col in df.columns if 'label' in col.lower() or 'vulnerable' in col.lower() or 'target' in col.lower()]
        if label_cols:
            print(f"\n🏷️  Label columns found: {label_cols}")
            for col in label_cols:
                print(f"\n{col} distribution:")
                print(df[col].value_counts())


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

if __name__ == "__main__":
    # Initialize downloader
    downloader = DatasetDownloader(output_dir="datasets")
    
    # Option 1: Download all at once
    print("Starting dataset download...")
    results = downloader.download_all(include_cleanvul=False)
    
    # Option 2: Download individually
    # downloader.download_bigvul()
    # downloader.download_diversevul()
    # downloader.download_crossvul()
    
    # View summary
    print("\n" + "="*60)
    print("📊 DATASET SUMMARY")
    print("="*60)
    summary = downloader.get_dataset_info()
    if not summary.empty:
        print(summary.to_string(index=False))
    
    # Inspect a dataset
    if 'bigvul' in downloader.log:
        downloader.inspect_dataset('bigvul', n_rows=3)
