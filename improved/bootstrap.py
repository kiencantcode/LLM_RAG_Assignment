"""95% bootstrap intervals for the difference between two runs, resampling cited documents
(questions citing the same document are not independent). Reads improved/results/per_question.csv,
so run improved/score.py first. Questions without a document number each form their own cluster.
  python improved/bootstrap.py
"""
import pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "improved"))
import numpy as np, pandas as pd
import rag

M = ["Cosine_Similarity", "Jaccard_Similarity", "Token_Overlap", "BLEU_Score", "ROUGE_L"]
r = pd.read_csv(ROOT / "improved/results/per_question.csv")
rng = np.random.default_rng(0)
for s, base in (("test", "A_baseline"), ("held", "A_baseline"), ("test", "E_closed_book")):
    g = rag.load_set(s).gold
    a = r[(r.set == s) & (r.run == base)].set_index("idx")
    b = r[(r.set == s) & (r.run == "F_hybrid_legal_512")].set_index("idx")
    cl = pd.Series([x if x != "Không trích xuất được" else f"u{i}" for i, x in g.items()], index=g.index)
    print(f"\n{s}: F_hybrid_legal_512 - {base}  ({cl.nunique()} clusters)")
    for m in M:
        d = b[m] - a[m]
        gs = [v.values for _, v in d.groupby(cl)]
        bs = [np.concatenate([gs[k] for k in rng.integers(0, len(gs), len(gs))]).mean() for _ in range(3000)]
        print(f"  {m:20s} {d.mean():+.3f}  95% CI [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
