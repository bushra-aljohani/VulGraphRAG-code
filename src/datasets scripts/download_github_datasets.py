"""Download BigVul and CleanVul from GitHub"""
from dataset_downloader import DatasetDownloader

downloader = DatasetDownloader()

print("="*60)
print("DOWNLOADING BIGVUL FROM GITHUB")
print("="*60)
result_bigvul = downloader.download_bigvul()

print("\n" + "="*60)
print("DOWNLOADING CLEANVUL FROM GITHUB")
print("="*60)
result_cleanvul = downloader.download_cleanvul()

print("\n" + "="*60)
print("DOWNLOAD SUMMARY")
print("="*60)
summary = downloader.get_dataset_info()
if not summary.empty:
    print(summary.to_string(index=False))
else:
    print("No datasets in log yet")
