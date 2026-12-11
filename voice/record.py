"""Record yourself reading each query in voice/queries.csv.

Usage (from the repo root):
  python voice/record.py <speaker_name> [--start q05]
For each query: press Enter to start, read the query aloud, press Enter to stop.
Type r + Enter to redo the last clip, q + Enter to quit (finished clips are kept).
Saves voice/audio/recorded/<speaker_name>/<id>.wav (16 kHz, 16-bit, mono).
Needs: pip install sounddevice
"""
import argparse
import csv
import os
import queue
import wave

import numpy as np
import sounddevice as sd

SR = 16000
HERE = os.path.dirname(os.path.abspath(__file__))


def record_until_enter():
    q = queue.Queue()
    with sd.InputStream(samplerate=SR, channels=1, dtype="int16",
                        callback=lambda data, *_: q.put(data.copy())):
        input("  recording... press Enter to stop")
    chunks = []
    while not q.empty():
        chunks.append(q.get())
    return np.concatenate(chunks) if chunks else np.zeros((0, 1), dtype="int16")


def save(path, audio):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(audio.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("speaker")
    ap.add_argument("--start", default=None, help="query id to start from, e.g. q05")
    a = ap.parse_args()
    out = os.path.join(HERE, "audio", "recorded", a.speaker)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(HERE, "queries.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if a.start:
        rows = rows[[r["id"] for r in rows].index(a.start):]

    i = 0
    while i < len(rows):
        r = rows[i]
        cmd = input(f"\n[{r['id']}] {r['query']}\n  Enter = start, r = redo previous, q = quit: ").strip().lower()
        if cmd == "q":
            break
        if cmd == "r" and i > 0:
            i -= 1
            continue
        audio = record_until_enter()
        secs = len(audio) / SR
        if secs < 0.5:
            print("  too short, try again")
            continue
        save(os.path.join(out, f"{r['id']}.wav"), audio)
        print(f"  saved {r['id']}.wav ({secs:.1f} s)")
        i += 1
    print(f"\nClips in {out}: {len(os.listdir(out))}")


if __name__ == "__main__":
    main()
