"""Download BigVul dataset from Hugging Face"""
from dataset_downloader import DatasetDownloader

print("="*70)
print("DOWNLOADING BIGVUL FROM HUGGING FACE")
print("="*70)
print("\nDataset: bstee615/bigvul")
print("This may take several minutes depending on dataset size...")
print()

downloader = DatasetDownloader()
result = downloader.download_from_huggingface('bigvul', 'bstee615/bigvul')

if result:
    print("\n" + "="*70)
    print("✅ BIGVUL DOWNLOAD COMPLETE!")
    print("="*70)
    
    # Show statistics
    import pandas as pd
    df = pd.read_csv('datasets/bigvul.csv')
    print(f"\nDataset Statistics:")
    print(f"  Samples: {len(df):,}")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Memory: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
    
    if 'target' in df.columns or 'vul' in df.columns:
        target_col = 'target' if 'target' in df.columns else 'vul'
        vc = df[target_col].value_counts()
        print(f"\n  Class distribution:")
        for label, count in vc.items():
            print(f"    {label}: {count:,} ({count/len(df)*100:.2f}%)")
else:
    print("\n" + "="*70)
    print("❌ BIGVUL DOWNLOAD FAILED")
    print("="*70)
