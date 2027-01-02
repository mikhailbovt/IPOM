# Compositional instructions with SCAN

[IPOM](../../README.md) / [Benchmarks](../README.md) / SCAN

Can an instruction built from familiar operations still run after one of
those operations changes? This adapter learns a small rule table, uses
[IPOM KeyMemory](../../src/ipom/keys.py) to store it and tests local revisions.

## Bring the dataset

The repository contains the adapter and aggregate results. Get the data
from [Brenden Lake's SCAN repository](https://github.com/brendenlake/SCAN/tree/c4b756cbc010d75c912f16c42c8f15dc6b7e6c8f).
The following commands select the exact upstream revision and preserve line
endings. Start at the IPOM repository root with its Python environment active.

```bash
git clone --no-checkout https://github.com/brendenlake/SCAN.git ../SCAN
git -C ../SCAN -c core.autocrlf=false checkout --detach c4b756cbc010d75c912f16c42c8f15dc6b7e6c8f
python benchmarks/scan/run.py ../SCAN --check
```

An existing checkout at the same revision works offline. The [reader](data.py)
checks the upstream README, license and six split files by SHA-256.
Add `--csv ../scan-results.csv` to save a new copy of the [18 reference rows](../results/scan.csv).
The dataset retains its [upstream license](https://github.com/brendenlake/SCAN/blob/c4b756cbc010d75c912f16c42c8f15dc6b7e6c8f/LICENSE).

## What is supplied and what is learned

The [transducer](induce.py) can split a command into at most two clauses,
join them in either order, reuse action templates and repeat a clause.
It sees integer codes. It infers primitive mappings, output order,
multipliers and templates from the training pairs. The resulting table
has 20 cells of width 16 with a presence bit stored as one byte per cell.
Together the tensors occupy 1,300 bytes. This excludes the executor and
the phrase control, which keeps whole training clauses.

The test call receives encoded commands. The [scorer](run.py) compares the
entire output grid including the stop symbol and padding. It also checks
for train/test overlap. Each split uses a different code permutation.

| Split | Composed programs | Stored clauses only | Reversed order | Repetition disabled |
| --- | ---: | ---: | ---: | ---: |
| Simple | 4,182 / 4,182 | 4,182 | 242 | 470 |
| Length | 3,920 / 3,920 | 776 | 236 | 0 |
| Add primitive **jump** | 7,706 / 7,706 | 326 | 218 | 860 |

The last three columns show exact-program counts on the same test set.
The simple split alone cannot distinguish composition from clause lookup.
These outcomes depend on the supplied grammar. They do not measure
open-ended language understanding by the neural kernel.

## Change one primitive twice

First give `jump` the same action as `walk`. Then change `jump` to `look`.
The first change makes the two instructions indistinguishable in a cached
output. The second separates them again. Repeat with `run` and `walk`.

In both trials the address-specific update revises all 7,706 test programs
and preserves 13,203 distinct training commands that do not use `jump`.
Replacing the shared symbol throughout the previous outputs gets only
5,942 test programs right and breaks 5,943 independent commands.
Retention is reported separately from test accuracy.

**Dataset citation.** Brenden M. Lake and Marco Baroni (2018).
[Generalization without systematicity](https://arxiv.org/abs/1711.00350), ICML.
