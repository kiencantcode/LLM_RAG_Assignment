"""Download the four models used by the project into .cache/hf (about 13 GB).
Run once before run_all.sh, which works offline.
  python download_models.py
"""
import os, pathlib, time
ROOT = pathlib.Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import snapshot_download

MODELS = [
    "keepitreal/vietnamese-sbert",      # dense embeddings (baseline and ours)
    "BAAI/bge-reranker-v2-m3",          # cross-encoder reranker (ours)
    "Qwen/Qwen1.5-1.8B",                # baseline LLM
    "Qwen/Qwen2.5-3B-Instruct",         # our LLM
]

for m in MODELS:
    for attempt in range(5):            # downloads of large files sometimes reset; retry
        try:
            print("downloading", m, flush=True)
            snapshot_download(m, ignore_patterns=["*.onnx", "onnx/*", "*.h5", "*.msgpack", "*.ot",
                                                  "*.gguf", "eval/*", "imgs/*"])
            break
        except Exception as e:
            print("  retry after error:", e, flush=True); time.sleep(10)
    else:
        raise SystemExit(f"could not download {m}")
print("done")
