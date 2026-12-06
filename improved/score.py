"""Score every run with the notebook metrics; split by whether the cited document is in the corpus."""
import pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "baseline"), str(ROOT / "improved")]
import numpy as np, pandas as pd
import rag
from evaluate import score, doc_key
from sentence_transformers import SentenceTransformer
emb = SentenceTransformer("keepitreal/vietnamese-sbert", device="cpu")
METRICS = ["Cosine_Similarity", "Jaccard_Similarity", "Token_Overlap", "BLEU_Score", "ROUGE_L"]
all_rows = []
for s in ("test", "held"):
    df = rag.load_set(s)
    runs = {p.stem.split("_", 2)[2]: {r["idx"]: r for r in rag.read(p)} for p in sorted(rag.RUNS.glob(f"pred_{s}_*.jsonl"))}
    b = rag.read(ROOT / "baseline" / ("results" if s == "test" else "results_held") / "predictions.jsonl")
    if b: runs["A_baseline"] = {int(df.index[r["idx"]]): r for r in b}
    for name, preds in runs.items():
        if set(preds) != set(df.index): print("INCOMPLETE", s, name, len(preds)); continue
        for i in df.index:
            r = preds[i]; gold = doc_key(df.gold[i])
            all_rows.append(dict(set=s, run=name, idx=i, covered=df.covered[i], **score(r["answer"], str(df.a[i]).strip(), emb),
                hit5=float(gold in {doc_key(x) for x in r["retrieved"]}), words=len(r["answer"].split()),
                abstain=any(x in r["answer"].lower()[:300] for x in ("không tìm thấy", "không có thông tin", "không đủ thông tin", "không có quy định")),
                truncated=r["new_tokens"] >= (512 if "512" in name else 256), seconds=r["seconds"]))
res = pd.DataFrame(all_rows); out = ROOT / "improved/results"; out.mkdir(exist_ok=True)
res.to_csv(out / "per_question.csv", index=False)
cols = METRICS + ["hit5", "words", "abstain", "truncated", "seconds"]
t = pd.concat([res.assign(subset="all"), res.assign(subset=np.where(res.covered, "covered", "uncovered"))])
t = t.groupby(["set", "subset", "run"])[cols].mean().round(4); t.insert(0, "n", pd.concat([res.assign(subset="all"), res.assign(subset=np.where(res.covered, "covered", "uncovered"))]).groupby(["set", "subset", "run"]).size())
t.to_csv(out / "summary.csv"); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); print(t)
rng = np.random.default_rng(0)
for s, run in res[["set", "run"]].drop_duplicates().values:
    if run == "A_baseline": continue
    a = res[(res.set == s) & (res.run == "A_baseline")].set_index("idx"); b = res[(res.set == s) & (res.run == run)].set_index("idx")
    if not len(a): continue
    for m in METRICS:
        d = (b[m] - a[m]).values; bs = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
        print(s, run, m, f"diff {d.mean():+.4f} 95% CI [{np.percentile(bs,2.5):+.4f}, {np.percentile(bs,97.5):+.4f}]")
