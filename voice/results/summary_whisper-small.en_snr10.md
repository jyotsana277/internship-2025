# Spoken-query results: openai/whisper-small.en, telephony SNR 10 dB, seed 0

20 queries over 10 topic docs. Doc accuracy = correct topic file among the returned chunks.

| Input | Clips | WER | Sparse top-1 | Sparse top-3 | Dense top-1 | Dense top-3 | Same top-1 as typed (sparse / dense) |
|---|---|---|---|---|---|---|---|
| typed | 20 | n/a | 80% | 100% | 90% | 100% | n/a |
| recorded speech, clean | 20 | 2.8% | 80% | 100% | 85% | 100% | 100% / 90% |
| recorded speech, telephony | 20 | 6.8% | 85% | 100% | 90% | 100% | 95% / 85% |
| tts speech, clean | 60 | 1.7% | 80% | 100% | 87% | 100% | 98% / 88% |
| tts speech, telephony | 60 | 5.1% | 80% | 100% | 85% | 100% | 98% / 87% |
