# Nyaya-Bodh

An offline, multilingual legal Q&A assistant for the Bharatiya Nyaya Sanhita (BNS) 2023, with IPC-to-BNS clause comparison and government scheme discovery. The whole pipeline runs on your own machine: a local Sarvam-M GGUF model through llama.cpp, local multilingual embeddings, and a FAISS index on disk. No API keys are needed: the model, the embeddings and the index all run locally.

Built for the Nyaya-Sahayak track (Governance & Access to Justice).

## Demo

A 72-second screen recording, with narration, of the app running locally (`localhost:7860`, sarvam-m 24B Q4 on CPU): [docs/demo/nyaya_bodh_demo.mp4](docs/demo/nyaya_bodh_demo.mp4)

Hindi question ("BNS ke tahat hatya ki saza kya hai?"), answered in Hindi with BNS citations, the cited source sections, and the disclaimer:

![Hindi Q&A with BNS citations](docs/demo/qa_hindi.png)

IPC vs BNS lookup for IPC 420:

![IPC 420 mapped to BNS 318(4)](docs/demo/ipc_vs_bns.png)

## What it does

A user types a question in Hindi or English (e.g., "What is the punishment for theft under BNS?" or "BNS me chori ki saza kya hai?") and the system:

1. Retrieves the relevant BNS sections using semantic search over a local FAISS index.
2. Generates a grounded answer in the user's language with section citations.
3. Surfaces matching government schemes from `gov_myscheme`.
4. Provides a side-by-side IPC to BNS clause comparison for legacy queries.

## Architecture

```
                     User Query (Hindi / English)
                                 |
                     +---------- v ----------+
                     |   Gradio UI (local)   |
                     +---------- + ----------+
                                 |
              +------------------+------------------+
              |                  |                  |
      +-------v-------+  +-------v-------+  +-------v-------+
      |  Q&A Pipeline |  |  IPC vs BNS   |  | Scheme Finder |
      |     (RAG)     |  |   Compare     |  |  (embedding   |
      +-------+-------+  +-------+-------+  |   match)      |
              |                  |          +-------+-------+
     +--------+---------+        |                  |
     |                  |        |                  |
+----v-------------+ +--v-----------------+         |
| sarvam-m 24B Q4  | | FAISS index        |         |
| GGUF, llama.cpp  | | (local disk)       |         |
+------------------+ +--+-----------------+         |
                        |        |                  |
              +---------v--------v------------------v------+
              |  Parquet artifacts (local)                 |
              |  or Delta tables when Spark is available   |
              |  bns_chunks | ipc_bns_map | schemes        |
              +---------------------+----------------------+
                                    |
                            +-------v--------+
                            |   MLflow       |
                            |  (queries,     |
                            |   retrievals,  |
                            |   responses)   |
                            +----------------+
```

A renderable mermaid version is in `docs/architecture.md`.

### Keeping answers grounded

- The system prompt allows only the retrieved BNS text. If the answer is not in it, the model must say so and suggest a legal professional. It must never invent a section number, punishment, or fine.
- Every factual claim is cited as `[BNS Section X]`, 2 to 4 citations per answer, and the source chunks are shown under the answer.
- Retrieved chunks below a cosine score of 0.55 are dropped (the top hit is always kept so the answer panel has something to cite).
- `src/llm.py` strips sarvam-m reasoning preambles (`<think>` blocks or "Okay, let me..." openings) only when a clear answer boundary is found, so the answer itself is never cut.
- Answers come back in the question's language and always end with a "general information, not legal advice" disclaimer.

## Repository layout

```
nyaya-bodh/
├── README.md
├── requirements.txt
├── .env.example
├── config.py
├── src/
│   ├── ingestion.py        # parse BNS text; Parquet locally, Delta tables with Spark
│   ├── chunking.py
│   ├── embeddings.py       # sentence-transformers (local)
│   ├── vector_store.py     # FAISS
│   ├── retrieval.py
│   ├── llm.py              # llama-cpp-python GGUF client
│   ├── ipc_bns_compare.py
│   ├── scheme_finder.py
│   ├── prompts.py
│   └── pipeline.py
├── app/
│   └── app.py              # Gradio UI
├── notebooks/              # optional Databricks path
│   ├── 01_data_ingestion.ipynb
│   ├── 02_build_embeddings.ipynb
│   └── 03_evaluation.ipynb
├── data/
│   ├── bns_sections.txt
│   ├── ipc_bns_mapping.csv
│   ├── schemes.csv
│   └── eval_questions.json
├── tests/
│   └── test_pipeline.py
├── scripts/
│   ├── setup.sh
│   └── run_local.sh
└── docs/
    └── architecture.md
```

## How to run (local, offline)

Tested on Python 3.10 and 3.11.

1. Get a GGUF quantisation of `sarvamai/sarvam-m` (Q4_K_M works on CPU) and note its path. The 24B Q4 model needs about 14 to 16 GB of RAM; first load takes 30 to 60 seconds.
2. Install and configure:

```bash
git clone https://github.com/DA25M014/Nyaya-Bodh nyaya-bodh
cd nyaya-bodh

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and set LLAMA_MODEL_PATH to your .gguf file
```

3. Build the index and start the app:

```bash
bash scripts/setup.sh
python -m app.app
```

Or run `bash scripts/run_local.sh`, which runs setup first if the index is missing. The Gradio UI starts at `http://127.0.0.1:7860`.

`scripts/setup.sh` ingests the bundled BNS text, scheme table, and IPC-to-BNS mapping into `./artifacts/` as Parquet files and builds the FAISS index. No Spark cluster is needed. The sentence-transformers model is downloaded once on first use; after that everything runs without a network connection.

To use a GPU, set `LLAMA_N_GPU_LAYERS` in `.env`.

## Optional: Databricks

`src/ingestion.py` writes Delta tables (`legal.bns_chunks`, `legal.ipc_bns_map`, `legal.schemes`) when Spark is available. The notebooks in `notebooks/` run the same pipeline on Databricks:

1. `01_data_ingestion.ipynb` writes the three Delta tables.
2. `02_build_embeddings.ipynb` builds the FAISS index and caches the tables as Parquet under `ARTIFACTS_DIR`.
3. `03_evaluation.ipynb` runs the eval set and logs to MLflow.

The notebooks assume the repo is at `/Workspace/Repos/nyaya-bodh` and that `LLAMA_MODEL_PATH` points to a GGUF file the cluster can read.

## Demo steps

1. Start the app.
2. In the "Ask a Question" tab, paste: `What is the punishment for theft under the new BNS?`
   Expected: a grounded answer citing BNS Section 303, with the source chunk shown below the answer.
3. Ask in Hindi: `BNS me dhokhadhadi ki saza kya hai?`
   Expected: a Hindi answer citing BNS Section 318 (cheating).
4. In the "IPC vs BNS" tab, enter `420` in the IPC section box.
   Expected: IPC 420 (cheating) mapped to BNS Section 318(4), with a short summary of changes.
5. Below every Q&A answer, the "Related Government Schemes" panel lists matching schemes (e.g., legal aid schemes for questions about access to justice).

## Models used

- Generation: `sarvam-m` (24B, Apache 2.0) as a local GGUF file via `llama-cpp-python`. Any chat GGUF works through `LLAMA_MODEL_PATH`; `src/llm.py` is the single swap point. A smaller model such as `sarvam-1` uses the same code path on machines with less RAM.
- Embeddings: `paraphrase-multilingual-MiniLM-L12-v2` (sentence-transformers, local) for chunks, queries, and scheme matching.

## Datasets

This is a prototype corpus; the code does not depend on its size.

- BNS 2023 (`data/bns_sections.txt`): a curated subset of 26 sections covering offences against the body, property, public tranquillity, and women. For the full code, drop the Gazette PDF into `data/bns.pdf` and re-run `scripts/setup.sh`.
- IPC-to-BNS mapping (`data/ipc_bns_mapping.csv`): 32 clause-level mappings of legacy IPC sections to their BNS equivalents.
- Government schemes (`data/schemes.csv`): 20 schemes drawn from the `gov_myscheme` open dataset.

## Evaluation

`data/eval_questions.json` holds 18 Hindi and English questions, each with its expected BNS section. `notebooks/03_evaluation.ipynb` reports retrieval hit rate at top 1 and top 5 and an LLM-as-judge score (correctness 0 to 5, citation match 0 or 1), all logged to MLflow. Unit tests for parsing and chunking run with `pytest`.

## Configuration

All configuration lives in `config.py` and can be overridden with environment variables or `.env`:

- `LLAMA_MODEL_PATH`: path to the GGUF model. Required.
- `LLAMA_N_CTX`: default `4096`.
- `LLAMA_N_THREADS`: default lets llama.cpp choose.
- `LLAMA_N_GPU_LAYERS`: default `0` (CPU only).
- `LLAMA_MAX_TOKENS`: default `512`.
- `ST_MODEL_NAME`: embedding model, default `paraphrase-multilingual-MiniLM-L12-v2`.
- `ST_CACHE_DIR`: optional cache directory for the embedding model.
- `CHUNK_TOKENS`: default `512`.
- `CHUNK_OVERLAP`: default `64`.
- `RETRIEVAL_TOP_K`: default `5`.
- `ARTIFACTS_DIR`: default `./artifacts`.
- `MLFLOW_EXPERIMENT_NAME`: default `nyaya-bodh`.

## License

MIT. Datasets retain their original licenses (Open Government Data License for `data.gov.in`, BNS 2023 is in the public domain as a Government of India enactment).
