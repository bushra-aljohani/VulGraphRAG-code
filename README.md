# VulGraphRAG

Code for the paper **"VulGraphRAG: An Empirical Study of Retrieval Strategies for Knowledge Graph-Grounded Multi-Agent Software Vulnerability Analysis"** (under review).

## Summary

VulGraphRAG grounds an LLM-based, multi-agent vulnerability analysis pipeline in a Neo4j Vulnerability Knowledge Graph (VKG). The VKG is built from four public vulnerability datasets (DiverseVul, BigVul, CleanVul, CrossVul) and enriched with CVE/CVSS data from the NVD. A Classifier Agent first labels each function zero-shot. A Reasoning Agent then re-assesses it using evidence retrieved from the VKG. The study compares retrieval strategies: keyword (Lucene full-text), language-routed keyword, CodeBERT vector, and hybrid keyword + vector with Reciprocal Rank Fusion (k = 60). The test set has 14,526 functions (1,586 vulnerable), listed in [`data/test_set_ids.csv`](data/test_set_ids.csv).

## Requirements

- Python 3.13
- Neo4j 5.26, run in Docker:
  ```bash
  docker run -d --name neo4j -p 7474:7474 -p 7687:7687 \
    -e NEO4J_AUTH=neo4j/<your-password> \
    neo4j:5.26
  ```
- A DeepSeek API key
- Python packages:
  ```bash
  pip install -r requirements.txt
  ```

## Setup

```bash
cp .env.example .env    # then fill in the values
```

| Variable | Used for |
|---|---|
| `DEEPSEEK_KEY` | DeepSeek API (classifier and retrieval configurations) |
| `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` | Neo4j connection |
| `NVD_API_KEY` | NVD API (optional; without it requests are rate-limited) |

Most scripts load `.env` automatically. `scripts/build_graph.py` and `scripts/visualize_graph_subgraph.py` read `NEO4J_PASSWORD` from the shell environment and use the default URI `bolt://localhost:7687` and user `neo4j`.

## Repository layout

```
src/datasets scripts/   dataset download, SQLite build, NVD enrichment
src/MultiAgents/        Classifier Agent and the retrieval configurations
scripts/                knowledge graph, embeddings, evaluation, figures
data/test_set_ids.csv   test-set sample IDs, labels, source dataset, language
```

All scripts find `datasets.db` in the repository root, so run them from there.

## Run order

**1. Download the datasets** into `datasets/`:
```bash
python "src/datasets scripts/dataset_downloader.py"        # DiverseVul, CrossVul, BigVul (Hugging Face)
python "src/datasets scripts/download_github_datasets.py"  # BigVul and CleanVul
```
CleanVul may need a manual download from its GitHub repository (see `download_cleanvul()` in `dataset_downloader.py`). The files are expected in `datasets/`.

**2. Build the SQLite database** (`datasets.db`) and add NVD data:
```bash
python "src/datasets scripts/dataset_builder.py"
python "src/datasets scripts/nvd.py"
```
`nvd.py` sets the database path (line 20) and the `.env` path (line 17) as absolute paths. Change them to your local paths before running.

**3. Build the knowledge graph** in Neo4j from table `rag_index_final`:
```bash
python scripts/build_graph.py
```

**4. Create the CodeBERT embeddings** (`microsoft/codebert-base`, 768-dim) and the vector index `sample_code_vector`:
```bash
python "scripts/Embed samples.py"
```

**5. Run the Classifier Agent.** It classifies the samples in table `eval_detector_results`:
```bash
python src/MultiAgents/detector.py
```

**6. Run the retrieval configurations:**

| Configuration | Script | Results table |
|---|---|---|
| Keyword | `src/MultiAgents/verifier_graph_v1.py` | `eval_verifier_results_graph_v2` |
| Routed Keyword | `src/MultiAgents/verfier_graph_v2.py` | `eval_verifier_results_graph_v3` |
| Vector | `src/MultiAgents/verifier_graph_v4.py` | `eval_verifier_results_graph` |
| Hybrid (RRF, k = 60) | `src/MultiAgents/verifier_graph_v5.py` | `eval_verifier_results_graph_v5` |

Script filenames keep their original names from the experiments, so the numbers in the filenames do not match the configuration order.

The Keyword, Routed Keyword and Vector scripts write to `eval_verifier_results_graph`. The evaluation scripts read the Keyword and Routed Keyword results from `eval_verifier_results_graph_v2` and `eval_verifier_results_graph_v3`, so save the table under those names after those runs. The Keyword and Routed Keyword scripts create the Neo4j full-text index `sample_code_fulltext` if it does not exist.

Each script accepts `--limit N` for a test run and `--concurrency N` for parallel API calls.

**7. Evaluate:**
```bash
python scripts/compare_all_versions.py                       # accuracy, precision, recall, F1
python "scripts/Retrieval metrics vulgraphrag.py" --top-k 5  # Precision/Recall/HitRate/MRR/NDCG/MAP@5
python scripts/recompute_stats_readonly.py --db datasets.db --out ../vulgraphrag_stats
                                                             # MCC, 95% CIs, McNemar tests on the 14,526-sample test set
python scripts/visualize_graph_schema.py                     # VKG schema figure -> docs/
python scripts/visualize_graph_subgraph.py                   # sampled VKG subgraph figure -> docs/
```
`recompute_stats_readonly.py` opens the database read-only and requires `--out` to be outside the folder that contains `datasets.db`.

## LLM

All agents call the DeepSeek API through the OpenAI-compatible client (model name `deepseek-chat` in the code).

## Datasets

`datasets.db` is not included because of its size. The datasets can be obtained from:

- DiverseVul: https://github.com/wagner-group/diversevul (Hugging Face: [`bstee615/diversevul`](https://huggingface.co/datasets/bstee615/diversevul))
- BigVul: https://github.com/ZeoVan/MSR_20_Code_vulnerability_CSV_Dataset (Hugging Face: [`bstee615/bigvul`](https://huggingface.co/datasets/bstee615/bigvul))
- CleanVul: https://github.com/yikun-li/CleanVul
- CrossVul: https://zenodo.org/records/4734050 (Hugging Face: [`hitoshura25/crossvul`](https://huggingface.co/datasets/hitoshura25/crossvul))
- NVD API: https://nvd.nist.gov/developers/vulnerabilities

A prepared copy of the database, including the intermediate and result tables used by the evaluation scripts, is available from the corresponding author upon reasonable request.

## Citation

```bibtex
@article{vulgraphrag2026,
  title   = {VulGraphRAG: An Empirical Study of Retrieval Strategies for Knowledge Graph-Grounded Multi-Agent Software Vulnerability Analysis},
  author  = {Aljohani, Bushra Salama and Aljuhani, Abdulmajeed},
  year    = {2026},
  note    = {Under review}
}
```

## License

MIT. See [LICENSE](LICENSE).
