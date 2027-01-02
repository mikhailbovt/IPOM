# Multi-query associative recall

[IPOM](../../README.md) / [Benchmarks](../README.md) / MQAR

How often can a memory return a value after a delay? The answer changes
when we ask for **every** query in a sequence to be right.

## Run

Use an installed IPOM package with PyTorch and NumPy. The quick run builds
16 sequences per length and pair setting. The full run builds 1,000. Both
use one CPU thread. The generator is local and makes no network requests.

```bash
python benchmarks/mqar/run.py quick
python benchmarks/mqar/run.py full --check
```

Add `--csv ../recall.csv` for a new file of counts and input fingerprints.
Use the [reference environment](../README.md#reference-environment) to match
the recorded hashes. The timer covers the predictor, including allocation.
It excludes data generation, independent replay and scoring.

## What the model receives

The [generator](data.py) implements the noisy test profiles from the
[Zoology MQAR task](https://github.com/HazyResearch/zoology/tree/1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb).
It places unique keys and values in disjoint vocabulary ranges, then
repeats keys among distractors. Vocabulary size is 8,192. The seven
(length, pairs) settings are (64, 4), (64, 8), (64, 16), (128, 32),
(256, 64), (512, 128) and (1,024, 256). See the [counts and seeds](../results/mqar.csv).

The [predictor](recall.py) sees token IDs. It reads the current token's
address **before** recording the previous token's successor. It receives
neither a query mask nor labels. At position `t` the last completed pair
that may affect an answer ends at `t - 1`.

Each address is the token ID modulo the slot count. Groups of 64 addresses
share a one-hot codebook. IPOM's [delta update](../../src/ipom/associative.py)
writes the successor. The first-write policy suppresses later changes to
occupied addresses, the last-write policy replaces them, and the disabled
control returns zero. These are prescribed policies, with no optimizer or
learned write decision.

## Read both metrics

| First-write slots | Correct queries / 508,000 | Perfect sequences / 7,000 | Private bytes per sequence |
| ---: | ---: | ---: | ---: |
| 64 | 136,204 | 1,252 | 264 |
| 256 | 300,274 | 2,161 | 1,032 |
| 1,024 | 441,254 | 3,190 | 4,104 |
| 4,096 | 497,546 | 4,590 | 16,392 |
| 8,192 | 508,000 | 7,000 | 32,776 |

Private bytes count one float32 cell per address and one int64 previous
address. The shared codebook adds 16,384 bytes. Inputs, outputs, temporary
tensors and framework memory are separate.

With 8,192 slots, the earliest occurrence of each key is its intended
pair, so first-write can be exact by construction. Last-write gets
502,888 correct queries and 5,115 perfect sequences at the same capacity.
If the intended value changes, first-write can keep a stale answer.

The [integer replay](run.py) checks all 14,784,000 token positions across
the seven policies and capacities. The recorded accuracy counts only
supervised query positions. At length 1,024 and 4,096 slots, 248,220 of
256,000 queries are correct but zero of 1,000 sequences are perfect.
This benchmark measures the specified addressing policy on this data distribution.
