# Spoken queries for sparse and dense search

A follow-up to the IIT Madras retrieval demo (December 2026). The original demo compares
BM25 (sparse) and all-MiniLM-L6-v2 embedding (dense) search on one Elasticsearch index, using
typed queries. This experiment asks: **what happens when the query is spoken, transcribed by
Whisper, and possibly heard over a phone line?**

## Setup

- **Corpus:** the 10 topic files in `docs/`, split into 134 one-sentence chunks with NLTK (same
  chunking and embedding model as `embed_index.py`), indexed into Elasticsearch 8.15.
- **Queries:** 20 questions in `queries.csv`, 2 per topic file, each labelled with the file
  that answers it.
- **Audio:** 80 clips.
  - `recorded`: the author reading all 20 queries on a laptop microphone (1 speaker).
  - `tts`: the same 20 queries in 3 synthetic Windows voices (David and Zira: US English;
    Hazel: UK English), from `make_tts.ps1`.
- **Conditions:** each clip is tested *clean* and as *telephony*: downsampled to 8 kHz,
  band-passed to 300-3400 Hz, with white noise added at 10 dB or 5 dB signal-to-noise ratio
  (fixed seed), then resampled to 16 kHz.
- **Speech recognition:** Whisper `base.en` (74M parameters) and `small.en` (244M), run on CPU
  through Hugging Face Transformers.
- **Metrics:**
  - **WER:** word error rate against the query text, after Whisper's English text normalizer.
  - **Top-1 / top-3 doc accuracy:** the correct topic file is the source of the first chunk /
    of any of the first 3 chunks returned.
  - **Same top-1 as typed:** the transcript returns the same first chunk as the typed query.

## Results

Typed queries (baseline): sparse top-1 80%, top-3 100%; dense top-1 90%, top-3 100%.

**Own voice (20 clips per row)**

| Whisper | Audio | WER | Sparse top-1 / top-3 | Dense top-1 / top-3 | Same top-1 as typed (sparse / dense) |
|---|---|---|---|---|---|
| base.en  | clean           | 5.1%  | 80% / 100% | 85% / 100% | 100% / 85% |
| base.en  | telephony 10 dB | 27.8% | 75% / 95%  | 70% / 100% | 75% / 60% |
| base.en  | telephony 5 dB  | 242.0%* | 35% / 55% | 65% / 80% | 30% / 40% |
| small.en | clean           | 2.8%  | 80% / 100% | 85% / 100% | 100% / 90% |
| small.en | telephony 10 dB | 6.8%  | 85% / 100% | 90% / 100% | 95% / 85% |

\* One clip sent Whisper into a repetition loop ("do more, do more, ..."), adding 297 extra
words. WER on the other 19 clips was 79.1%.

**Synthetic voices (60 clips per row)**

| Whisper | Audio | WER | Sparse top-1 / top-3 | Dense top-1 / top-3 | Same top-1 as typed (sparse / dense) |
|---|---|---|---|---|---|
| base.en  | clean           | 3.0%  | 80% / 100% | 87% / 100% | 98% / 90% |
| base.en  | telephony 10 dB | 11.6% | 77% / 97%  | 83% / 100% | 93% / 83% |
| base.en  | telephony 5 dB  | 19.5% | 75% / 93%  | 80% / 93%  | 88% / 73% |
| small.en | clean           | 1.7%  | 80% / 100% | 87% / 100% | 98% / 88% |
| small.en | telephony 10 dB | 5.1%  | 80% / 100% | 85% / 100% | 98% / 87% |

Full per-clip transcripts and scores: `results/rows_*.csv`.

## Findings

1. **Synthetic voices underestimate real errors.** On phone-line audio at 10 dB, Whisper
   base.en made 27.8% word errors on the real voice against 11.6% on synthetic voices.
2. **A larger model is enough to recover search here.** With small.en, phone-line WER on the
   real voice fell from 27.8% to 6.8%, and retrieval matched the typed baseline (top-3 100%
   for both methods).
3. **Dense search degrades more gracefully when transcripts break.** At 5 dB with base.en,
   dense search still found the right file in the top 3 for 80% of real-voice queries, against
   55% for BM25, because it can still use the words that were heard correctly.
4. **But dense top-1 is sensitive to tiny surface changes.** On clean real-voice audio the dense
   top result differed from the typed one on 10-15% of clips, while BM25 kept it on 100%. In
   one case (q05) the transcript had zero word errors: only capitalisation and punctuation
   differed ("What is long, short-term memory used for?"), yet the dense top result moved to
   the wrong file. Normalising transcripts (case, punctuation) before embedding is a cheap fix
   worth testing.
5. **Whisper can hallucinate on noisy audio.** At 5 dB one clip produced a long repeated
   phrase that has nothing to do with the speech, a known Whisper failure mode worth guarding
   against in production (for example, by capping output length or checking for repetition).

## Limitations

- Small scale: 20 queries, 134 chunks, one real speaker. The numbers show direction, not
  precise rates; one query is 5 percentage points.
- The phone line is simulated (band-pass and white noise), not real call audio or a real codec.
- Noise level is set against the average power of the whole clip, including silence, so real
  recordings with longer pauses get a slightly different effective noise level from the
  synthetic clips.
- One noise seed per run; small.en was not run at 5 dB.

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/pip install -r voice/requirements.txt
docker run -d --name es-voice -p 127.0.0.1:9200:9200 -e discovery.type=single-node \
  -e xpack.security.enabled=false docker.elastic.co/elasticsearch/elasticsearch:8.15.0
powershell -ExecutionPolicy Bypass -File voice/make_tts.ps1     # synthetic voices (Windows)
python voice/record.py <your-name>                              # optional: your own voice
python voice/eval_voice.py --snr 10
python voice/eval_voice.py --snr 5
python voice/eval_voice.py --model openai/whisper-small.en --snr 10
```

Audio files are not committed (`voice/audio/` is gitignored): synthetic clips can be
regenerated, and recordings are personal.

## Answer step: retrieval-augmented generation (RAG)

Added on the `rag-answers` branch (December 2026). The search above only *finds* passages; this
step *answers* the question from them, the generation half of RAG.

- **Retrieval:** dense search (all-MiniLM-L6-v2 on the same Elasticsearch index), top 3 chunks.
- **Generation:** Qwen2.5-1.5B-Instruct, an open model run locally on CPU (greedy decoding). The
  prompt numbers the 3 passages and tells the model to answer only from them, cite them as
  [1]-[3], and reply "Not in the documents." when they do not contain the answer.
- **Question sets:** the 20 typed questions; the same 20 spoken by the author and transcribed over
  simulated phone audio at 10 dB by Whisper base.en (27.8% WER) and small.en (6.8% WER); and
  5 on-topic questions whose answers are **not** in the corpus (`unanswerable.csv`).
- **Metrics (automatic):**
  - **Answer correct:** the answer contains the key fact(s) in `answer_key.csv`, written from the
    corpus sentence that answers each question. Strict: an answer drawn from the model's own
    background knowledge instead of the passage counts as wrong.
  - **Correct cite:** at least one cited passage comes from the right topic file.
  - **Refused:** the model said "Not in the documents."

Code: `voice/rag_answer.py`. Results: `results/rag_summary.md`, per-answer rows in
`results/rag_rows.csv`.

| Questions | n | Right file in top 3 | Answer correct | Refused | Cited the right passage |
|---|---|---|---|---|---|
| Typed | 20 | 100% | 60% | 10% | 10% |
| Spoken, phone audio, Whisper base.en (27.8% WER) | 20 | 100% | 35% | 55% | 5% |
| Spoken, phone audio, Whisper small.en (6.8% WER) | 20 | 100% | 60% | 25% | 15% |
| Not answerable from the corpus | 5 | - | - | **100%** | - |

Mean generation time: 25 s per answer on a laptop CPU.

### Findings

1. **No made-up answers to unanswerable questions.** All 5 questions whose answers are not in the
   corpus (for example, who founded Elastic) got "Not in the documents."
2. **Bad transcripts make the model refuse rather than invent.** With Whisper base.en on phone
   audio, refusals rose from 10% to 55% and correct answers fell from 60% to 35%; garbled
   questions such as "What is wrong with nothing?" (for "what is prompt stuffing") were
   declined, not answered wrongly. With small.en the correct-answer rate was back at the typed
   level (60%). Better speech recognition, not a bigger LLM, recovered the answers.
3. **Retrieval was not the bottleneck.** The right topic file was in the top 3 for every
   question in every set; the misses came from the generation step.
4. **The 1.5B model mostly ignores the citation instruction.** Only 3 of 20 typed answers
   included a citation, even with an example in the prompt. Citations need a larger model or
   constrained output before they can be relied on.
5. **Some answers leak background knowledge.** For "what is predictive analytics" the model
   answered from general knowledge ("forecast future outcomes based on historical data")
   instead of the passage ("the application of ML to business problems").

### Limitations

- 20 questions, one real speaker, one small open model, greedy decoding. Each question is 5
  percentage points.
- "Answer correct" is a key-term check, not a human judgement; it is strict on partial answers.
- A human rating study has not been run yet. `results/rating_sheet.csv` holds the 20 typed
  answers with columns for correctness, usefulness and made-up facts, ready for 5-8 raters.

### Reproduce

```bash
python voice/rag_answer.py          # needs Elasticsearch running; downloads Qwen2.5-1.5B (~3 GB) once
```
