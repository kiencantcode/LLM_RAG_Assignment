"""Demo of the final system.
  python demo.py              answer the sample questions
  python demo.py -i           ask your own questions
  python demo.py -q "..."     ask one question
Needs the built indexes and an NVIDIA GPU (about 3 GB free). The reranker runs on the CPU.
"""
import argparse, pathlib, sys, textwrap, time
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "improved"))
import rag

SAMPLES = [
    "Những chức danh và mã số ngạch nào được quy định cho công chức thuộc chuyên ngành Ngân hàng?",  # cited document is in the corpus
    "Người lao động được nghỉ bao nhiêu ngày trong dịp Tết Nguyên đán năm 2025?",
    "Soft OTP là gì và có những loại nào?",  # cited document is NOT in the corpus
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-q"); ap.add_argument("-i", action="store_true")
    a = ap.parse_args()
    print("Loading (about a minute)...", flush=True)
    retriever = rag.Retriever("hybrid", device="cpu")
    tok, model = rag.load_llm()

    def ask(q):
        t = time.time(); hits = retriever(q)
        ans, _, _ = rag.answer(tok, model, rag.messages(q, hits, "legal"), 512)
        print("\n" + "=" * 80 + f"\nCÂU HỎI: {q}\n" + "-" * 80)
        print("\n".join(textwrap.fill(l, 100) for l in ans.split("\n")))
        print("-" * 80 + "\nNGUỒN TRUY XUẤT:")
        for h in hits: print(f"  [{h['score']:.2f}] {rag.doc_number(h['source'])}: {h['text'][:80]!r}")
        print(f"({time.time() - t:.0f}s)", flush=True)

    if a.i:
        while (q := input("\nCâu hỏi (Enter để thoát): ").strip()): ask(q)
    else:
        for q in [a.q] if a.q else SAMPLES: ask(q)


if __name__ == "__main__":
    main()
