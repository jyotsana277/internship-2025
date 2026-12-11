"""Answer step on top of the spoken-query search: retrieval-augmented generation (RAG).

For each question, the top-3 chunks from dense search (all-MiniLM-L6-v2 on Elasticsearch, the
same index as eval_voice.py) are numbered and given to an open LLM (Qwen2.5-1.5B-Instruct, run
locally on CPU), which must answer from those passages only, cite them as [1]-[3], or reply
"Not in the documents."

Question sets:
  typed         the 20 typed questions in queries.csv
  base_phone    the same 20 as spoken by the author and transcribed by Whisper base.en
                over simulated phone audio at 10 dB (from results/rows_whisper-base.en_snr10.csv)
  small_phone   as above with Whisper small.en (results/rows_whisper-small.en_snr10.csv)
  unanswerable  5 on-topic questions whose answers are NOT in the corpus (unanswerable.csv)

Automatic metrics (no human labels needed):
  retrieval hit    the correct topic file is among the 3 passages
  answered         the model gave an answer rather than "Not in the documents"
  correct cite     at least one cited passage comes from the correct topic file
  answer correct   the answer contains the key facts from answer_key.csv (written from the
                   corpus sentence that answers each question; ";" = all of, "|" = any of)
  word support     share of the answer's content words that appear in the passages it cites
                   (a rough lexical faithfulness check, not a judgement of correctness)
  refused          (unanswerable set) the model said "Not in the documents"

It also writes results/rating_sheet.csv for a small human rating study (typed questions).

Usage (Elasticsearch on localhost:9200, from the repo root):
  python voice/rag_answer.py
  python voice/rag_answer.py --limit 3      # quick smoke test
"""
import argparse
import csv
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_voice import ES_URL, EMB_MODEL, INDEX, build_index  # noqa: E402

LLM = "Qwen/Qwen2.5-1.5B-Instruct"
REFUSAL = "Not in the documents."
SYSTEM = ("You answer questions using ONLY the numbered passages provided. "
          "Answer in one or two complete sentences, and end each sentence with the number of "
          "the passage it comes from, for example: ELIZA was an early chatbot [2]. "
          "Never reply with only a citation. "
          f"If the passages do not contain the answer, reply exactly: {REFUSAL}")
STOP = set("""a an the of to in on for and or but is are was were be been being it its this that
these those with as by at from into than then so such can could may might will would do does did
not no yes what which who whom how why when where there their they them he she his her we you i
also about over more most other some any each many much very just only use used using""".split())


def retrieve(es, emb, q, k=3):
    r = es.search(index=INDEX, size=k, query={"script_score": {
        "query": {"match_all": {}},
        "script": {"source": "cosineSimilarity(params.v, 'embedding') + 1.0",
                   "params": {"v": emb.encode(q).tolist()}}}})
    return [(h["_source"]["filename"], h["_source"]["chunk_text"]) for h in r["hits"]["hits"]]


def content_words(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP and len(w) > 1]


def key_match(answer, key):
    """key: groups separated by ';' (all required), alternatives by '|' (any)."""
    a = answer.lower()
    def has(term):
        return re.search(r"(?<![a-z])" + re.escape(term), a) is not None
    return int(all(any(has(t) for t in g.split("|")) for g in key.split(";")))


def score(answer, passages, target, key=""):
    refused = REFUSAL.lower().rstrip(".") in answer.lower()
    cited = sorted({int(n) for n in re.findall(r"\[(\d)\]", answer) if 1 <= int(n) <= len(passages)})
    files = [f for f, _ in passages]
    words = content_words(re.sub(r"\[\d\]", " ", answer))
    cited_text = " ".join(passages[n - 1][1] for n in cited).lower()
    cited_words = set(content_words(cited_text))
    support = (sum(w in cited_words for w in words) / len(words)) if (words and cited) else ""
    return {
        "retrieval_hit": int(target in files) if target else "",
        "answered": int(not refused),
        "refused": int(refused),
        "cited": " ".join(map(str, cited)),
        "correct_cite": int(any(files[n - 1] == target for n in cited)) if target else "",
        "answer_correct": (key_match(answer, key) if not refused else 0) if key else "",
        "word_support": round(support, 3) if support != "" else "",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions per set")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()

    import torch
    from elasticsearch import Elasticsearch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    es = Elasticsearch(ES_URL)
    if not es.ping():
        raise SystemExit("Elasticsearch is not running on " + ES_URL)
    emb = SentenceTransformer(EMB_MODEL)
    print(f"Indexed {build_index(es, emb)} chunks")
    tok = AutoTokenizer.from_pretrained(LLM)
    llm = AutoModelForCausalLM.from_pretrained(LLM, torch_dtype=torch.float32)
    llm.eval()

    def generate(question, passages):
        ctx = "\n".join(f"[{i}] {t}" for i, (_, t) in enumerate(passages, 1))
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Passages:\n{ctx}\n\nQuestion: {question}"}]
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True)
        with torch.no_grad():
            out = llm.generate(**enc, max_new_tokens=120, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    # ---- question sets
    with open(os.path.join(HERE, "queries.csv"), encoding="utf-8") as f:
        typed = list(csv.DictReader(f))
    target = {q["id"]: q["target_doc"] for q in typed}
    with open(os.path.join(HERE, "answer_key.csv"), encoding="utf-8") as f:
        keys = {r["id"]: r["key_terms"] for r in csv.DictReader(f)}
    sets = [("typed", [(q["id"], q["query"], q["target_doc"]) for q in typed])]
    for name, model in (("base_phone", "whisper-base.en"), ("small_phone", "whisper-small.en")):
        with open(os.path.join(HERE, "results", f"rows_{model}_snr10.csv"), encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f)
                    if r["set"] == "recorded" and r["condition"] == "telephony"]
        sets.append((name, [(r["id"], r["transcript"], target[r["id"]]) for r in rows]))
    with open(os.path.join(HERE, "unanswerable.csv"), encoding="utf-8") as f:
        sets.append(("unanswerable", [(r["id"], r["query"], "") for r in csv.DictReader(f)]))

    os.makedirs(a.out, exist_ok=True)
    out_rows = []
    for set_name, qs in sets:
        for qid, question, tgt in qs[: a.limit or None]:
            passages = retrieve(es, emb, question)
            t0 = time.time()
            answer = generate(question, passages)
            row = {"set": set_name, "id": qid, "question": question, "target_doc": tgt,
                   "passages": " | ".join(f for f, _ in passages), "answer": answer,
                   "seconds": round(time.time() - t0, 1),
                   **score(answer, passages, tgt, keys.get(qid, "") if tgt else "")}
            out_rows.append(row)
            print(f"{set_name:<12} {qid} {row['seconds']:>5}s  {answer[:90]!r}")

    with open(os.path.join(a.out, "rag_rows.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)

    # ---- summary
    def pct(rows, key):
        vals = [r[key] for r in rows if r[key] != ""]
        return f"{100 * sum(vals) / len(vals):.0f}%" if vals else "-"

    def mean(rows, key):
        vals = [r[key] for r in rows if r[key] != ""]
        return f"{sum(vals) / len(vals):.2f}" if vals else "-"

    lines = [f"# RAG answers: {LLM}, dense top-3 passages", "",
             "| Question set | n | Retrieval hit | Answered | Answer correct | Correct cite | Word support | Refused |",
             "|---|---|---|---|---|---|---|---|"]
    for set_name, _ in sets:
        rs = [r for r in out_rows if r["set"] == set_name]
        if not rs:
            continue
        lines.append(f"| {set_name} | {len(rs)} | {pct(rs, 'retrieval_hit')} | {pct(rs, 'answered')} | "
                     f"{pct(rs, 'answer_correct')} | {pct(rs, 'correct_cite')} | {mean(rs, 'word_support')} | "
                     f"{pct(rs, 'refused')} |")
    secs = [r["seconds"] for r in out_rows]
    lines += ["", f"Mean generation time: {sum(secs) / len(secs):.1f} s per answer on CPU."]
    with open(os.path.join(a.out, "rag_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- human rating sheet (typed questions)
    with open(os.path.join(a.out, "rating_sheet.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "answer", "correct (1-5)", "useful (1-5)",
                    "made-up facts? (y/n)", "rater", "comments"])
        for r in out_rows:
            if r["set"] == "typed":
                w.writerow([r["id"], r["question"], r["answer"], "", "", "", "", ""])


if __name__ == "__main__":
    main()
