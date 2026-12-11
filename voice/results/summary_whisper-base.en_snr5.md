# Spoken-query results: openai/whisper-base.en, telephony SNR 5 dB, seed 0

20 queries over 10 topic docs. Doc accuracy = correct topic file among the returned chunks.

| Input | Clips | WER | Sparse top-1 | Sparse top-3 | Dense top-1 | Dense top-3 | Same top-1 as typed (sparse / dense) |
|---|---|---|---|---|---|---|---|
| typed | 20 | n/a | 80% | 100% | 90% | 100% | n/a |
| recorded speech, clean | 20 | 5.1% | 80% | 100% | 85% | 100% | 100% / 85% |
| recorded speech, telephony | 20 | 242.0% | 35% | 55% | 65% | 80% | 30% / 40% |
| tts speech, clean | 60 | 3.0% | 80% | 100% | 87% | 100% | 98% / 90% |
| tts speech, telephony | 60 | 19.5% | 75% | 93% | 80% | 93% | 88% / 73% |
