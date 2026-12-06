# RAG for Vietnamese Legal Question Answering

A retrieval-augmented generation (RAG) system that answers questions about Vietnamese law from a corpus of 16,439 legal documents, together with the baseline it improves on.

- **Baseline:** 2,000-character chunks, `vietnamese-sbert` + FAISS, top 5, Qwen1.5-1.8B.
- **Improved:** article-level chunks, BM25 + dense hybrid search, `bge-reranker-v2-m3` reranking, legal prompt, Qwen2.5-3B-Instruct (4-bit).

| | Cosine | Jaccard | Token overlap | BLEU | ROUGE-L |
|---|---|---|---|---|---|
| Baseline, first 100 questions | 0.5868 | 0.1462 | 0.1924 | 0.1407 | 0.1672 |
| **Improved, first 100** | **0.7087** | **0.2569** | **0.2903** | **0.2117** | **0.1936** |
| Baseline, held-out 100 | 0.5603 | 0.1481 | 0.1678 | 0.1115 | 0.1499 |
| **Improved, held-out 100** | **0.7387** | **0.2877** | **0.3124** | **0.2172** | **0.2219** |

## Requirements

- Python 3.11
- NVIDIA GPU with at least 4 GB of memory and CUDA drivers
- 16 GB RAM, about 30 GB of free disk (models 13 GB, indexes 2.2 GB)
- Windows, Linux or Google Colab. `run_all.sh` needs bash (Git Bash on Windows).

## Installation

```bash
git clone https://github.com/kiencantcode/LLM_RAG_Assignment.git
cd LLM_RAG_Assignment

python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux:    source .venv/bin/activate

# PyTorch with CUDA (pick the build that matches your driver at pytorch.org)
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# the four models, about 13 GB, stored in .cache/hf/
python download_models.py
```

Check the GPU: `python -c "import torch; print(torch.cuda.is_available())"` should print `True`.

On Windows, set `PYTHONUTF8=1` (PowerShell: `$env:PYTHONUTF8=1`) so Vietnamese text prints correctly.

## Dataset

Included in the repository:

- `Dataset/export_1/`: 16,439 legal documents (`.txt`; file name = document number with `/` written as `_`)
- `RES.xlsx`: 2,745 questions with reference answers and cited document numbers
- `improved/coverage.csv`: which questions cite a document present in the corpus (recreated by `improved/coverage.py`)

## Build the indexes (once, about 1 hour)

```bash
python baseline/build_index.py   # dense index -> baseline/index/   (~40 min on a 4 GB GPU)
python improved/coverage.py      # coverage of the questions -> improved/coverage.csv
python improved/rag.py bm25      # article chunks + BM25 -> improved/index/  (~10 min)
```

## Run

**Ask questions:**

```bash
python demo.py                    # three sample questions
python demo.py -q "Soft OTP là gì và có những loại nào?"
python demo.py -i                 # interactive; empty line to quit
```

Each answer is printed with its five source passages, their document numbers and reranker scores. Loading takes about 30 s, each answer about 1 minute.

`Demo.ipynb` runs the same system on five questions and also shows the reference answer and the metrics.

**Use it from Python:**

```python
import sys; sys.path.insert(0, "improved")
import rag
retriever = rag.Retriever("hybrid")            # "dense", "bm25" or "hybrid"
q = "Mức phạt khi vượt đèn đỏ là bao nhiêu?"
hits = retriever(q)                            # 5 passages: source, text, score
tok, model = rag.load_llm()                    # Qwen2.5-3B-Instruct, 4-bit
answer, _, _ = rag.answer(tok, model, rag.messages(q, hits, "legal"), 512)
print(answer)
```

## Reproduce the experiments (about 8 hours on a 4 GB GPU)

```bash
bash run_all.sh
```

It runs, in order: retrieval with the three methods on both question sets, the baseline (A), the step-by-step variants B, C, D, F and the no-retrieval control E, the held-out runs, then scoring. Every step skips questions that already have an answer, so it can be stopped and restarted.

| Run | Change |
|---|---|
| A | Baseline |
| B | A + Qwen2.5-3B-Instruct, simple prompt |
| C | B + article chunks, hybrid search, reranker |
| D | C + legal prompt |
| F | D + 512 new tokens (final system) |
| E | Same LLM without retrieval (control) |

Outputs:

- `improved/runs/`: retrieved passages (`retr_*`) and answers (`pred_*`)
- `baseline/results/`, `baseline/results_held/`: baseline answers and scores
- `improved/results/summary.csv`: mean scores per run, split by covered/uncovered questions
- `python improved/bootstrap.py`: 95% document-level bootstrap intervals

Single steps can also be run directly, for example:

```bash
python improved/rag.py retrieve --set test --mode hybrid
python improved/rag.py generate --set test --mode hybrid --prompt legal --run F_hybrid_legal_512 --max_new 512
python improved/score.py
```

**Question sets:** `test` = the first 100 rows of `RES.xlsx`. `held` = the 30 covered questions after row 100 plus 70 uncovered ones drawn with seed 0.

## Project structure

```
baseline/build_index.py   baseline chunking, embeddings and FAISS index
baseline/evaluate.py      baseline generation and the five metrics
improved/rag.py           improved system: chunking, BM25, hybrid retrieval, reranking, prompts, generation
improved/coverage.py      which questions cite a document in the corpus
improved/score.py         scores all runs
improved/bootstrap.py     bootstrap confidence intervals
demo.py, Demo.ipynb       demonstration
download_models.py        downloads the models
run_all.sh                runs every experiment
Baseline.ipynb            original baseline notebook
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `CUDA out of memory` | Close other programs using the GPU. For index building, lower `batch_size=64` in `baseline/build_index.py`. |
| Generation takes minutes per answer | GPU memory is full and the system uses shared memory; close other GPU programs. |
| Model not found | Run `python download_models.py` (`run_all.sh` works offline). |
| `UnicodeEncodeError` on Windows | Set `PYTHONUTF8=1`. |
| `run_all.sh` ends immediately | Every answer already exists; move `improved/runs/` and `baseline/results*/` aside to regenerate. |
