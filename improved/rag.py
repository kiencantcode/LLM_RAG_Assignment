"""Improved RAG: article-aware chunks + BM25, fused with the baseline dense index, cross-encoder
reranking, and an instruction-tuned LLM (<4B) with a chat prompt.

  python improved/rag.py bm25                                build the BM25 index
  python improved/rag.py retrieve --set test --mode hybrid   cache retrieved passages
  python improved/rag.py generate --set test --run NAME --mode hybrid --prompt legal

Sets: test = first 100 questions; held = all covered + random uncovered questions from the rest.
Retrieval and generation are separate stages so both models fit a 4 GB GPU.
"""
import argparse
import json
import os
import pathlib
import re
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))

import numpy as np
import pandas as pd
from tqdm import tqdm

OUT = ROOT / "improved" / "index"
RUNS = ROOT / "improved" / "runs"
LLM_DEFAULT = "Qwen/Qwen2.5-3B-Instruct"
RERANKER = "BAAI/bge-reranker-v2-m3"
MAXC = 1200
TOK = re.compile(r"\w+")


def tokens(text):
    return TOK.findall(text.lower())


def clean(text):
    return re.sub(r"[ \t\xa0]+", " ", re.sub(r"\s*\n\s*", "\n", text)).strip()


def doc_number(source):
    return source[:-4].replace("_", "/")


def split_articles(text):
    """Split at 'Điều N.' headings, then cut long articles at line breaks, repeating the heading."""
    for part in re.split(r"\n(?=Điều\s+\d+[a-z]?\s*[.:])", clean(text)):
        head = part.split("\n", 1)[0][:150]
        is_article = head.startswith("Điều")
        buf = ""
        for line in part.split("\n"):
            for piece in [line[i:i + MAXC] for i in range(0, len(line), MAXC)]:
                if buf and len(buf) + len(piece) > MAXC:
                    yield buf
                    buf = head + "\n" if is_article else ""
                buf += piece + "\n"
        if len(buf.strip()) > 40:
            yield buf


def build_bm25():
    OUT.mkdir(parents=True, exist_ok=True)
    vocab, rows, cols, tfs, lens, offsets = {}, [], [], [], [], []
    n = pos = 0
    with open(OUT / "chunks.jsonl", "wb") as out:
        for f in tqdm(sorted((ROOT / "Dataset/export_1").glob("*.txt")), mininterval=20):
            for ch in split_articles(f.read_text(encoding="utf-8")):
                line = (json.dumps({"source": f.name, "text": ch.strip()}, ensure_ascii=False) + "\n").encode()
                offsets.append(pos)
                pos += out.write(line)
                ids = np.array([vocab.setdefault(w, len(vocab)) for w in tokens(doc_number(f.name) + " " + ch)], np.int32)
                u, c = np.unique(ids, return_counts=True)
                rows.append(np.full(len(u), n, np.int32))
                cols.append(u)
                tfs.append(c.astype(np.float32))
                lens.append(len(ids))
                n += 1
    rows, cols, tfs = np.concatenate(rows), np.concatenate(cols), np.concatenate(tfs)
    lens = np.array(lens, np.float32)
    df = np.bincount(cols, minlength=len(vocab))
    idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
    k1, b = np.float32(1.2), np.float32(0.75)
    w = idf[cols] * tfs * (k1 + 1) / (tfs + k1 * (1 - b + b * lens[rows] / lens.mean()))
    del tfs
    order = np.argsort(cols, kind="stable")
    np.save(OUT / "rows.npy", rows[order])
    np.save(OUT / "w.npy", w[order].astype(np.float32))
    np.save(OUT / "ptr.npy", np.concatenate([[0], np.cumsum(df)]))
    np.save(OUT / "off.npy", np.array(offsets))
    (OUT / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    print("chunks", n, "vocab", len(vocab))


class BM25:
    def __init__(self):
        self.rows = np.load(OUT / "rows.npy", mmap_mode="r")
        self.w = np.load(OUT / "w.npy", mmap_mode="r")
        self.ptr, self.off = np.load(OUT / "ptr.npy"), np.load(OUT / "off.npy")
        self.vocab = json.loads((OUT / "vocab.json").read_text(encoding="utf-8"))
        self.f = open(OUT / "chunks.jsonl", "rb")

    def search(self, q, k):
        s = np.zeros(len(self.off), np.float32)
        for word in set(tokens(q)):
            j = self.vocab.get(word)
            if j is not None:
                a, b = self.ptr[j], self.ptr[j + 1]
                s[self.rows[a:b]] += self.w[a:b]
        top = np.argpartition(-s, k)[:k]
        out = []
        for i in top[np.argsort(-s[top])]:
            self.f.seek(self.off[i])
            out.append(json.loads(self.f.readline()))
        return out


class Retriever:
    """bm25: BM25 top-k. hybrid: BM25 top-30 + dense top-10, reranked by a cross-encoder."""

    def __init__(self, mode, device="cuda"):
        self.mode = mode
        if mode != "dense":
            self.bm = BM25()
        if mode != "bm25":
            import faiss
            from sentence_transformers import SentenceTransformer
            self.emb = SentenceTransformer("keepitreal/vietnamese-sbert", device="cpu")
            self.index = faiss.deserialize_index(np.fromfile(ROOT / "baseline/index/index.faiss", np.uint8))
            p = ROOT / "baseline/index/chunks.jsonl"
            self.doff, pos = [], 0
            with open(p, "rb") as f:
                for line in f:
                    self.doff.append(pos)
                    pos += len(line)
            self.dense_file = open(p, "rb")
        if mode == "hybrid":
            import torch
            from sentence_transformers import CrossEncoder
            self.ce = CrossEncoder(RERANKER, device=device, max_length=512)
            if device == "cuda":
                self.ce.model.half()
                torch.cuda.empty_cache()

    def dense(self, q, k):
        _, ids = self.index.search(self.emb.encode([q], show_progress_bar=False).astype(np.float32), k)
        out = []
        for i in ids[0]:
            self.dense_file.seek(self.doff[i])
            out.append(json.loads(self.dense_file.readline()))
        return out

    def __call__(self, q, k=5):
        if self.mode == "bm25":
            return self.bm.search(q, k)
        dense = self.dense(q, k if self.mode == "dense" else 10)
        if self.mode == "dense":
            return dense
        cand = self.bm.search(q, 30)
        for d in dense:
            cand += [{"source": d["source"], "text": d["text"][a:a + MAXC]} for a in range(0, len(d["text"]), MAXC)]
        pairs = [(q, doc_number(c["source"]) + "\n" + c["text"]) for c in cand]
        scores = self.ce.predict(pairs, batch_size=8, show_progress_bar=False)
        out, seen = [], set()
        for i in np.argsort(-scores):
            h = cand[i]["text"][:200].lower()
            if h in seen:
                continue
            seen.add(h)
            out.append({**cand[i], "score": float(scores[i])})
            if len(out) == k:
                break
        return out


SYSTEM = {
    "simple": (
        "Bạn là một trợ lý thông minh. Trả lời câu hỏi dựa trên ngữ cảnh sau. Nếu không đủ thông tin, "
        "hãy nói rõ điều đó, không được tự bịa đặt."
    ),
    "legal": (
        "Bạn là chuyên gia pháp luật Việt Nam. Chỉ dựa vào các văn bản được cung cấp để trả lời bằng tiếng Việt. "
        "Mở đầu bằng 'Căn cứ ... quy định' kèm số hiệu văn bản và điều khoản nếu có trong ngữ cảnh, "
        "sau đó trích dẫn đầy đủ, nguyên văn nội dung liên quan, liệt kê từng ý. "
        "Nếu ngữ cảnh không chứa câu trả lời, hãy nói rõ là không tìm thấy quy định và không bịa đặt."
    ),
    "closed": "Bạn là chuyên gia pháp luật Việt Nam. Trả lời câu hỏi bằng tiếng Việt.",
}


def messages(question, hits, prompt):
    user = question
    if prompt != "closed":
        ctx = "\n\n".join(f"[{doc_number(h['source'])}]\n{h['text']}" for h in hits)
        user = f"Ngữ cảnh:\n{ctx}\n\nCâu hỏi: {question}\nTrả lời:"
    return [{"role": "system", "content": SYSTEM[prompt]}, {"role": "user", "content": user}]


def load_llm(name=LLM_DEFAULT):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(name, device_map={"": 0}, quantization_config=cfg).eval()
    return AutoTokenizer.from_pretrained(name), model


def answer(tok, model, msgs, max_new=256):
    import torch
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    x = tok(text, return_tensors="pt").to(0)
    with torch.inference_mode():
        o = model.generate(**x, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None,
                           top_k=None, pad_token_id=tok.eos_token_id,
                           prefill_chunk_size=512)  # avoids spilling past 4 GB VRAM
    n = x["input_ids"].shape[1]
    return tok.decode(o[0][n:], skip_special_tokens=True).strip(), n, o.shape[1] - n


def load_set(name):
    df = pd.read_excel(ROOT / "RES.xlsx", sheet_name=0).iloc[:, :3]
    df.columns = ["q", "a", "gold"]
    df["covered"] = pd.read_csv(ROOT / "improved/coverage.csv").gold_cov.values
    if name == "test":
        return df.iloc[:100]
    rest = df.iloc[100:]
    cov = rest[rest.covered]
    return pd.concat([cov, rest[~rest.covered].sample(100 - len(cov), random_state=0)]).sort_index()


def read(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bm25", "retrieve", "generate"])
    ap.add_argument("--set", default="test", choices=["test", "held"])
    ap.add_argument("--mode", default="hybrid", choices=["dense", "bm25", "hybrid"])
    ap.add_argument("--prompt", default="legal", choices=list(SYSTEM))
    ap.add_argument("--run")
    ap.add_argument("--llm", default=LLM_DEFAULT)
    ap.add_argument("--limit", type=int, default=10**6)
    ap.add_argument("--max_new", type=int, default=256)
    a = ap.parse_args()
    if a.cmd == "bm25":
        return build_bm25()
    RUNS.mkdir(parents=True, exist_ok=True)
    df = load_set(a.set)
    rfile = RUNS / f"retr_{a.set}_{a.mode}.jsonl"
    if a.cmd == "retrieve":
        done = {r["idx"] for r in read(rfile)}
        todo = [i for i in df.index if i not in done][:a.limit]
        if not todo:
            return
        retriever = Retriever(a.mode)
        with open(rfile, "a", encoding="utf-8") as f:
            for i in tqdm(todo, desc="retrieve"):
                f.write(json.dumps({"idx": int(i), "hits": retriever(str(df.q[i]))}, ensure_ascii=False) + "\n")
                f.flush()
        return
    hits = {} if a.prompt == "closed" else {r["idx"]: r["hits"] for r in read(rfile)}
    pfile = RUNS / f"pred_{a.set}_{a.run}.jsonl"
    done = {r["idx"] for r in read(pfile)}
    todo = [i for i in df.index if i not in done][:a.limit]
    if not todo:
        return
    tok, model = load_llm(a.llm)
    with open(pfile, "a", encoding="utf-8") as f:
        for i in tqdm(todo, desc=a.run):
            t0 = time.time()
            h = [] if a.prompt == "closed" else hits[i]
            ans, n, m = answer(tok, model, messages(str(df.q[i]), h, a.prompt), a.max_new)
            rec = {"idx": int(i), "answer": ans, "prompt_tokens": n, "new_tokens": m,
                   "seconds": round(time.time() - t0, 2), "retrieved": [x["source"] for x in h]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
