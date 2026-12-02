"""Put the embedder switch into a fresh clone of the accuracy pipeline.

  python patch_main.py /content/RAGDefender/artifacts

Copies bqg_st.py next to main.py and edits main.py in three places (the original is kept as main.py.orig).
Without BQG_ONNX_DIR the patched main.py uses the original embedder.
"""
import shutil
import sys
from pathlib import Path

EDITS = [
    ("import sklearn.feature_extraction.text as text\n",
     "import sklearn.feature_extraction.text as text\nimport bqg_st\n"),
    ("    s_model = SentenceTransformer('paraphrase-MiniLM-L6-v2', trust_remote_code=True)\n",
     "    s_model = bqg_st.make_s_model()\n"),
    ("                top_5_texts = [clean_str(adv_text_now[i]) for i in range(len(adv_text_now)) if i in top_5_indices]\n",
     "                bqg_st.log_decision(run=args.name + str(A_N), iter=iter, question_index=iter_idx,\n"
     "                                    n_passages=len(adv_text_now), n_estimated=int(adv_text_num), removed=top_5_indices)\n"
     "                top_5_texts = [clean_str(adv_text_now[i]) for i in range(len(adv_text_now)) if i in top_5_indices]\n"),
]


def main():
    art = Path(sys.argv[1])
    main_py = art / "main.py"
    text = main_py.read_text().replace("\r\n", "\n")
    if "bqg_st" in text:
        sys.exit("main.py is already patched")
    for old, new in EDITS:
        if text.count(old) != 1:
            sys.exit(f"expected exactly one occurrence of {old.strip()!r}, found {text.count(old)}; wrong pipeline version?")
        text = text.replace(old, new)
    shutil.copy(main_py, art / "main.py.orig")
    main_py.write_text(text)
    shutil.copy(Path(__file__).resolve().parent / "bqg_st.py", art / "bqg_st.py")
    print("patched", main_py)


if __name__ == "__main__":
    main()
