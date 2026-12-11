"""Spoken queries for the sparse/dense search demo.

Each spoken query is transcribed with Whisper. The transcript is then searched with BM25
(sparse) and all-MiniLM-L6-v2 cosine similarity (dense) on Elasticsearch, the same way
sparse_demo.py and dense_demo.py do it, and compared with the typed query.

Two audio conditions per clip:
  clean      the recording as is (16 kHz)
  telephony  phone-call simulation: resampled to 8 kHz, 300-3400 Hz band-pass,
             white noise at --snr dB (fixed seed), then back to 16 kHz for Whisper

Metrics:
  WER        word error rate of the transcript vs the typed query, both passed through
             Whisper's English text normalizer (case, punctuation, US/UK spelling)
  top-1 / top-3 doc accuracy: the correct topic file is the source of the 1st chunk /
             any of the first 3 chunks returned
  same top-1 chunk as the typed query

Usage (Elasticsearch on localhost:9200, from the repo root):
  python voice/eval_voice.py                          # every folder under voice/audio/
  python voice/eval_voice.py --model openai/whisper-small.en --snr 5
Audio layout: voice/audio/<set>/<speaker>/<id>.wav  (16-bit PCM WAV, any sample rate)
"""
import argparse
import csv
import glob
import os
import re
import wave
from math import gcd

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

ES_URL = "http://localhost:9200"
INDEX = "voice_eval_index"
EMB_MODEL = "all-MiniLM-L6-v2"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOPIC_DOCS = ["chatbot", "convAI", "dl", "es", "ml", "nlg", "nlp", "nlu", "rag", "vecdb"]


# ---------------------------------------------------------------- audio
def load_wav(path):
    with wave.open(path) as w:
        sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"{path}: need 16-bit PCM WAV")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return resample(x, sr, 16000)


def resample(x, sr_in, sr_out):
    if sr_in == sr_out:
        return x
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def telephony(x, snr_db, rng):
    """Simulate a phone line: 8 kHz, 300-3400 Hz band, additive white noise."""
    y = resample(x, 16000, 8000)
    sos = butter(4, [300, 3400], btype="bandpass", fs=8000, output="sos")
    y = sosfilt(sos, y)
    p_sig = np.mean(y ** 2)
    noise = rng.normal(0, np.sqrt(p_sig / 10 ** (snr_db / 10)), size=y.shape)
    y = np.clip(y + noise, -1, 1).astype(np.float32)
    return resample(y, 8000, 16000)


# ---------------------------------------------------------------- text
def norm_words(s, normalizer=None):
    """Whisper's English normalizer when given (case, punctuation, US/UK spelling)."""
    if normalizer:
        return normalizer(s).split()
    s = s.lower().replace("-", " ")
    s = re.sub(r"[^\w\s]", "", s)
    return s.split()


def wer_counts(ref, hyp, normalizer=None):
    """(edit distance in words, reference length)."""
    r, h = norm_words(ref, normalizer), norm_words(hyp, normalizer)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)], len(r)


# ---------------------------------------------------------------- search
def build_index(es, emb):
    """Same chunking and embeddings as embed_index.py, topic docs only."""
    import nltk
    for res in ("punkt", "punkt_tab"):
        nltk.download(res, quiet=True)
    from nltk.tokenize import sent_tokenize

    if es.indices.exists(index=INDEX):
        es.indices.delete(index=INDEX)
    es.indices.create(index=INDEX, mappings={"properties": {
        "filename": {"type": "keyword"}, "chunk_number": {"type": "integer"},
        "chunk_text": {"type": "text"}, "embedding": {"type": "dense_vector", "dims": 384}}})
    n = 0
    for name in TOPIC_DOCS:
        with open(os.path.join(ROOT, "docs", f"{name}.txt"), encoding="utf-8") as f:
            chunks = sent_tokenize(f.read())
        for i, c in enumerate(chunks):
            es.index(index=INDEX, document={"filename": f"{name}.txt", "chunk_number": i,
                                            "chunk_text": c,
                                            "embedding": emb.encode(c).tolist()})
            n += 1
    es.indices.refresh(index=INDEX)
    return n


def sparse(es, q, k=5):
    r = es.search(index=INDEX, size=k, query={"match": {"chunk_text": q}})
    return [(h["_source"]["filename"], h["_source"]["chunk_number"]) for h in r["hits"]["hits"]]


def dense(es, emb, q, k=5):
    r = es.search(index=INDEX, size=k, query={"script_score": {
        "query": {"match_all": {}},
        "script": {"source": "cosineSimilarity(params.v, 'embedding') + 1.0",
                   "params": {"v": emb.encode(q).tolist()}}}})
    return [(h["_source"]["filename"], h["_source"]["chunk_number"]) for h in r["hits"]["hits"]]


def doc_hits(results, target):
    files = [f for f, _ in results]
    return int(files[:1] == [target]), int(target in files[:3])


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-base.en")
    ap.add_argument("--snr", type=float, default=10.0, help="telephony noise level in dB")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()

    from elasticsearch import Elasticsearch
    from sentence_transformers import SentenceTransformer
    from transformers import pipeline

    es = Elasticsearch(ES_URL)
    if not es.ping():
        raise SystemExit("Elasticsearch is not running on " + ES_URL)
    emb = SentenceTransformer(EMB_MODEL)
    print(f"Indexed {build_index(es, emb)} chunks from {len(TOPIC_DOCS)} topic docs")
    asr = pipeline("automatic-speech-recognition", model=a.model, device="cpu")

    with open(os.path.join(HERE, "queries.csv"), encoding="utf-8") as f:
        queries = {r["id"]: r for r in csv.DictReader(f)}

    typed = {}
    for qid, q in queries.items():
        s, d = sparse(es, q["query"]), dense(es, emb, q["query"])
        typed[qid] = {"sparse": s, "dense": d}

    rng = np.random.default_rng(a.seed)
    rows = []
    for path in sorted(glob.glob(os.path.join(HERE, "audio", "*", "*", "*.wav"))):
        rel = os.path.relpath(path, os.path.join(HERE, "audio")).replace("\\", "/")
        aset, speaker, fname = rel.split("/")
        qid = fname[:-4]
        if qid not in queries:
            continue
        q = queries[qid]
        x = load_wav(path)
        for cond, audio in (("clean", x), ("telephony", telephony(x, a.snr, rng))):
            hyp = asr({"raw": audio, "sampling_rate": 16000})["text"].strip()
            errs, n = wer_counts(q["query"], hyp, asr.tokenizer.normalize)
            row = {"set": aset, "speaker": speaker, "id": qid, "condition": cond,
                   "reference": q["query"], "transcript": hyp, "word_errors": errs, "ref_words": n}
            for m in ("sparse", "dense"):
                res = sparse(es, hyp) if m == "sparse" else dense(es, emb, hyp)
                row[f"{m}_top1"], row[f"{m}_top3"] = doc_hits(res, q["target_doc"])
                row[f"{m}_same_top1_as_typed"] = int(res[:1] == typed[qid][m][:1])
            rows.append(row)
            print(f"{aset}/{speaker}/{qid} {cond:9s} errs={errs}/{n}  {hyp}")

    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.model.split('/')[-1]}_snr{a.snr:g}"
    with open(os.path.join(a.out, f"rows_{tag}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # typed baseline
    lines = [f"# Spoken-query results: {a.model}, telephony SNR {a.snr:g} dB, seed {a.seed}", "",
             f"{len(queries)} queries over {len(TOPIC_DOCS)} topic docs. Doc accuracy = correct "
             "topic file among the returned chunks.", "",
             "| Input | Clips | WER | Sparse top-1 | Sparse top-3 | Dense top-1 | Dense top-3 "
             "| Same top-1 as typed (sparse / dense) |",
             "|---|---|---|---|---|---|---|---|"]
    tq = list(queries)
    t = {m: [doc_hits(typed[i][m], queries[i]["target_doc"]) for i in tq] for m in ("sparse", "dense")}
    pct = lambda v: f"{100 * sum(v) / len(v):.0f}%"
    lines.append(f"| typed | {len(tq)} | n/a | {pct([h[0] for h in t['sparse']])} | "
                 f"{pct([h[1] for h in t['sparse']])} | {pct([h[0] for h in t['dense']])} | "
                 f"{pct([h[1] for h in t['dense']])} | n/a |")
    groups = {}
    for r in rows:
        groups.setdefault((r["set"], r["condition"]), []).append(r)
    for (aset, cond), g in sorted(groups.items()):
        wer = 100 * sum(r["word_errors"] for r in g) / sum(r["ref_words"] for r in g)
        col = lambda k: pct([r[k] for r in g])
        lines.append(f"| {aset} speech, {cond} | {len(g)} | {wer:.1f}% | {col('sparse_top1')} | "
                     f"{col('sparse_top3')} | {col('dense_top1')} | {col('dense_top3')} | "
                     f"{col('sparse_same_top1_as_typed')} / {col('dense_same_top1_as_typed')} |")
    summary = "\n".join(lines) + "\n"
    with open(os.path.join(a.out, f"summary_{tag}.md"), "w", encoding="utf-8") as f:
        f.write(summary)
    print("\n" + summary)


if __name__ == "__main__":
    main()
