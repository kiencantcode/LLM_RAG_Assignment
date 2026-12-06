"""Baseline step 1: chunk the corpus, embed it, and build a FAISS index.

Same settings as Baseline.ipynb: lowercase + newline removal, 2000/50 character
chunks, vietnamese-sbert, unnormalised vectors with L2 distance (LangChain's default).
Embeddings are saved in shards, so an interrupted run resumes where it stopped.
"""
import json
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))

import faiss
import numpy as np
import torch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

DOCS = ROOT / "Dataset" / "export_1"
OUT = ROOT / "baseline" / "index"
EMBEDDING_MODEL = "keepitreal/vietnamese-sbert"
SHARD = 8192


def make_chunks(path):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000, chunk_overlap=50, length_function=len
    )
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as out:
        for f in tqdm(sorted(DOCS.glob("*.txt")), desc="chunking", mininterval=10):
            text = f.read_text(encoding="utf-8").replace("\n", " ").lower().strip()
            for chunk in splitter.split_text(text):
                out.write(json.dumps({"source": f.name, "text": chunk}, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main():
    (OUT / "shards").mkdir(parents=True, exist_ok=True)
    chunk_file = OUT / "chunks.jsonl"
    if not chunk_file.exists():
        make_chunks(chunk_file)
    with open(chunk_file, encoding="utf-8") as f:
        texts = [json.loads(line)["text"] for line in f]
    print(f"Total chunks: {len(texts)}", flush=True)

    model = SentenceTransformer(EMBEDDING_MODEL, device="cuda")
    model.half()  # fp16 for speed; the notebook used fp32
    print(f"max_seq_length: {model.max_seq_length}", flush=True)

    shards = []
    for n, i in enumerate(tqdm(range(0, len(texts), SHARD), desc="embedding")):
        path = OUT / "shards" / f"{n:04d}.npy"
        if not path.exists():
            vecs = model.encode(texts[i:i + SHARD], batch_size=64, show_progress_bar=False)
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, np.asarray(vecs, dtype=np.float32))
            tmp.replace(path)
        shards.append(path)
    torch.cuda.empty_cache()

    index = faiss.IndexFlatL2(model.get_sentence_embedding_dimension())
    for path in shards:
        vecs = np.load(path)
        assert np.isfinite(vecs).all(), f"non-finite embeddings in {path}"
        index.add(vecs)
    assert index.ntotal == len(texts)
    # serialize + Python I/O: avoids native path handling problems on Windows
    faiss.serialize_index(index).tofile(OUT / "index.faiss")
    print(f"Saved index with {index.ntotal} vectors", flush=True)


if __name__ == "__main__":
    main()
