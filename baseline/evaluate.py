"""Baseline step 2: retrieve top-5, generate with Qwen1.5-1.8B, and score.

Usage: python baseline/evaluate.py --n 100
Predictions are appended to a JSONL file, so an interrupted run resumes.
"""
import argparse
import json
import os
import pathlib
import re
import time
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))

import faiss
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

INDEX = ROOT / "baseline" / "index"
RESULTS = ROOT / "baseline" / "results"
EMBEDDING_MODEL = "keepitreal/vietnamese-sbert"
LLM = "Qwen/Qwen1.5-1.8B"
K = 5
MAX_NEW_TOKENS = 256

PROMPT = """
Bạn là một trợ lý thông minh. Trả lời câu hỏi dựa trên ngữ cảnh sau.
Nếu không đủ thông tin, hãy nói rõ điều đó, không được tự bịa đặt.

Ngữ cảnh:
{context}

Câu hỏi: {question}
Trả lời ngắn gọn và chính xác nhất có thể:
"""


# ---- metrics: copied from Baseline.ipynb ----
def normalize_text(text):
    text = str(text).lower().replace("\n", " ").strip()
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"\s+", " ", text)


def jaccard_similarity(pred, true):
    p, t = set(normalize_text(pred).split()), set(normalize_text(true).split())
    return len(p & t) / len(p | t) if p and t else 0.0


def token_overlap_score(pred, true):
    p, t = normalize_text(pred).split(), normalize_text(true).split()
    return sum((Counter(p) & Counter(t)).values()) / len(t) if t else 0.0


def bleu_score_simple(pred, true):
    p, t = normalize_text(pred).split(), normalize_text(true).split()
    if not p or not t:
        return 0.0
    overlap = sum((Counter(p) & Counter(t)).values())
    bp = 1.0 if len(p) >= len(t) else np.exp(1 - len(t) / len(p))
    return bp * overlap / len(p)


def rouge_l_score(pred, true):
    p, t = normalize_text(pred).split(), normalize_text(true).split()
    if not p or not t:
        return 0.0
    prev = [0] * (len(t) + 1)
    for a in p:
        cur = [0]
        for j, b in enumerate(t, 1):
            cur.append(prev[j - 1] + 1 if a == b else max(prev[j], cur[-1]))
        prev = cur
    precision, recall = prev[-1] / len(p), prev[-1] / len(t)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def score(pred, true, emb):
    cos = 0.0
    if pred and true:
        a, b = emb.encode([pred, true], show_progress_bar=False)
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return {
        "Cosine_Similarity": cos,
        "Jaccard_Similarity": jaccard_similarity(pred, true),
        "Token_Overlap": token_overlap_score(pred, true),
        "BLEU_Score": bleu_score_simple(pred, true),
        "ROUGE_L": rouge_l_score(pred, true),
    }


def doc_key(name):
    """'50/2024/TT-NHNN' and '50_2024_TT-NHNN_1.txt' -> the same key."""
    name = re.sub(r"\.txt$", "", str(name).strip())
    return re.sub(r"_\d{1,2}$", "", name.replace("/", "_")).strip("_ ").lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--held", action="store_true", help="use the held-out set from improved/rag.py")
    args = ap.parse_args()
    global RESULTS
    if args.held:
        RESULTS = ROOT / "baseline" / "results_held"
    RESULTS.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(ROOT / "RES.xlsx", sheet_name=0).head(args.n)
    if args.held:
        import sys
        sys.path.insert(0, str(ROOT / "improved"))
        from rag import load_set
        keep = load_set("held").index
        df = pd.read_excel(ROOT / "RES.xlsx", sheet_name=0).loc[keep].reset_index(drop=True)
    pred_file = RESULTS / "predictions.jsonl"
    done = {}
    if pred_file.exists():
        with open(pred_file, encoding="utf-8") as f:
            done = {r["idx"]: r for r in map(json.loads, f)}

    emb = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    with open(INDEX / "chunks.jsonl", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    corpus_keys = {doc_key(c["source"]) for c in chunks}

    todo = [i for i in range(len(df)) if i not in done]
    if todo:
        index = faiss.deserialize_index(np.fromfile(INDEX / "index.faiss", dtype=np.uint8))
        assert index.ntotal == len(chunks)
        tok = AutoTokenizer.from_pretrained(LLM)
        # 4-bit so it fits a 4 GB GPU; the notebook loads the model unquantised
        model = AutoModelForCausalLM.from_pretrained(
            LLM,
            device_map={"": 0},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            ),
        ).eval()
        for i in tqdm(todo, desc="generating"):
            question = str(df.iloc[i]["Câu Hỏi"])
            _, ids = index.search(emb.encode([question], show_progress_bar=False).astype(np.float32), K)
            hits = [chunks[j] for j in ids[0]]
            prompt = PROMPT.format(context="\n".join(h["text"] for h in hits), question=question)
            inputs = tok(prompt, return_tensors="pt").to(0)
            t0 = time.time()
            with torch.inference_mode():
                out = model.generate(
                    **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                    pad_token_id=tok.eos_token_id,
                )
            n_prompt = inputs["input_ids"].shape[1]
            rec = {
                "idx": i,
                "question": question,
                "ground_truth": str(df.iloc[i]["Trả lời"]).strip(),
                "gold_doc": str(df.iloc[i]["Số hiệu VBPL (Trích xuất)"]),
                "retrieved": [h["source"] for h in hits],
                "prompt": prompt,
                "prompt_tokens": n_prompt,
                "new_tokens": out.shape[1] - n_prompt,
                "seconds": round(time.time() - t0, 2),
                "answer": tok.decode(out[0][n_prompt:], skip_special_tokens=True).strip(),
            }
            done[i] = rec
            with open(pred_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    recs = [done[i] for i in range(len(df))]
    rows, rows_full = [], []
    for r in tqdm(recs, desc="scoring"):
        gold = doc_key(r["gold_doc"])
        rows.append({
            "idx": r["idx"],
            **score(r["answer"], r["ground_truth"], emb),
            "gold_in_corpus": gold in corpus_keys,
            "doc_hit@5": gold in {doc_key(s) for s in r["retrieved"]},
        })
        # prompt + answer, i.e. what a text-generation pipeline returns by default
        rows_full.append(score(r["prompt"] + r["answer"], r["ground_truth"], emb))

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "metrics_per_question.csv", index=False)
    summary = {
        "n": len(res),
        "answer_only": res.drop(columns="idx").astype(float).mean().round(4).to_dict(),
        "prompt_plus_answer": pd.DataFrame(rows_full).mean().round(4).to_dict(),
        "mean_prompt_tokens": float(np.mean([r["prompt_tokens"] for r in recs])),
        "mean_new_tokens": float(np.mean([r["new_tokens"] for r in recs])),
        "mean_seconds": float(np.mean([r["seconds"] for r in recs])),
        "empty_answers": sum(not r["answer"] for r in recs),
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
