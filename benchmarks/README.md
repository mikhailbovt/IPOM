# Benchmarks

[IPOM](../README.md) / Benchmarks &nbsp;·&nbsp; [Results](results/README.md) &nbsp;·&nbsp; [One decision](results/choice.md)

Start with the question you want to test. The local timing check measures shared computation. The two task adapters
isolate particular memory mechanisms. The two training experiments follow a complete
sequence of events, including a restart.

| Question | Protocol | Inputs and resources |
| --- | --- | --- |
| Can requests reuse an observation? | [Branching](#one-observation-many-requests) | CPU. Synthetic input. No training. |
| Does the address rule protect the first value? | [Multi-query associative recall](mqar/README.md) | Local generator. Quick and full CPU profiles. |
| Can a learned primitive change without breaking unrelated commands? | [SCAN](scan/README.md) | Three splits from a pinned external checkout. CPU. |
| Can a personal decision still affect an action after a long history? | [Five simulated years](lifetime/README.md) | One shared kernel in the demo, 32 in the full cohort. Reserve 3 or 40 GiB respectively. |
| Which operator completes the whole task under a given budget? | [Paired operator comparison](comparison/README.md) | Six learners, 384 training runs. 64-bit Windows CPU, 36 GiB free. |

## First run

From a trusted checkout with Python 3.11 or newer, use a fresh environment.
All commands below start at the repository root.

```bash
python -m pip install ".[dev]"
python -I -B benchmarks/branching.py
python benchmarks/mqar/run.py quick
python -I -B benchmarks/verify.py self-test
```

The short recall run evaluates 16 sequences at each setting. The self-test
checks how the verifier handles incomplete or changed records. To inspect
a decision without installing the package, run the [standard-library calculation](results/choice.md#recompute-the-two-decisions).

## One observation, many requests

Suppose eight instruments each report a reading. For each reading you need to
price several actions from the same initial state. The [branching benchmark](branching.py)
compares two batched calls using the same [kernel and bridge](../docs/stream.md#hold-one-reading-fixed-across-requests).

- The ordinary call receives an observation and carry for each request. Its inputs are expanded before timing.
- `CommonReason.alternatives` computes the first transition once per instrument and the second once per request.

| Requests per instrument | Ordinary rows through K | Shared rows through K |
| ---: | ---: | ---: |
| 1 | 16 | 16 |
| 4 | 64 | 40 |
| 16 | 256 | 136 |
| 64 | 1,024 | 520 |

For B readings and A requests this changes the number of rows from 2BA to
B(1+A). A hook checks the actual counts. The script compares all five returned
tensors, including the next carry. It then edits one request and checks the
other branches for exact equality.

The timer runs without hooks or gradients on one CPU thread using float64,
width 64 and fixed random parameters. It reports median microseconds per call
over ten blocks of five calls, alternating which method runs first. The
outputs still grow with the menu. Fewer transition rows can coexist with
higher latency for a small menu. Measure timings on your own host.

## Reference environment

The published training runs use 64-bit Windows, **CPython 3.13.15**,
**PyTorch 2.9.1+cpu** and **NumPy 2.3.5**. Use a fresh checkout of
`v0.2.0` and an ordinary installation inside a dedicated virtual
environment. With that Python selected, create the environment beside
the checkout and activate it in PowerShell.

```powershell
python -m venv ../ipom-env
../ipom-env/Scripts/Activate.ps1
python -m pip install "torch==2.9.1" --index-url https://download.pytorch.org/whl/cpu
python -m pip install "numpy==2.3.5" .
python -m pip check
python -I -B benchmarks/lifetime/reproduce.py check
python -I -B benchmarks/comparison/compare.py check
```

The comparison measures peak memory through the Windows process API.
The package and the two short adapters can run without that API.
The training drivers verify their own source files and the installed
IPOM package against their inventories. Editable installations, local
modifications or changed line endings can invalidate the check. Keep
assertions enabled. Use a trusted copy of the code and fresh output
directories outside the checkout on a data drive.

## Reproduce the tables

**Recall and composition.** Follow the [SCAN data instructions](scan/README.md#bring-the-dataset)
once. These commands compare every row, including the controls.

```bash
python benchmarks/mqar/run.py full --check
python benchmarks/scan/run.py ../SCAN --check
```

**Lifetime.** For a short rehearsal, run the [four-owner demo](lifetime/README.md#run-the-demonstration).
The following commands train the full cohort, check the saved evidence
and recalculate the three lifetime tables.

```powershell
python -I -B benchmarks/lifetime/reproduce.py full ../life-cohort
python -I -B benchmarks/verify.py lifetime ../life-cohort --example
python -I -B benchmarks/report.py lifetime ../life-cohort
```

**Operator comparison.** Allow several hours of CPU time for each large run.
Run the profiles separately when disk or memory is limited.

```powershell
python -I -B benchmarks/comparison/compare.py full ../comparison-output
python -I -B benchmarks/verify.py comparison ../comparison-output
python -I -B benchmarks/report.py comparison ../comparison-output
```

## What counts as a match?

1. The training drivers write stage logs, independent numerical checks and a final `RESULT.json`. Inspect the first failing stage before interpreting aggregate scores.
2. [verify.py](verify.py) checks nine groups of lifetime records or six groups of comparison records against fixed digests. The lifetime example also recalculates the first pair's choice from saved arrays. Timing, fresh identifiers and physical file layout may vary.
3. [report.py](report.py) rebuilds the [published CSV files](results/README.md#data-files) and compares them to the checkout. Use `--out ../new-tables` with a fresh directory to inspect a separate copy.

The repository includes the generators, adapters, scoring code and aggregate
tables. Full training produces large local files. A rerun on these disclosed
seeds tests reproducibility. An independent scientific replication needs
fresh draws, specified before examining the results.
