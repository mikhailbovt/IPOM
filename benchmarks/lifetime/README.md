# Five simulated years with one shared kernel

[IPOM](../../README.md) / [Benchmarks](../README.md) / Lifetime

Give two owners the same trained kernel and the same machine. Let each make
a different decision on day zero. Five simulated years later, will that
difference still affect which program the machine executes?

Each owner gets a private journal, observations and personal parameters.
The test trains a small system from scratch, generates its own events,
connects a new instrument and interrupts it halfway through a program.
A new process must finish the program and learn a further operation.

## Run the demonstration

Use the [reference environment](../README.md#reference-environment). Run from
the repository root with the environment active. Choose a fresh sibling
directory on a data drive. Reserve 3 GiB and several minutes of CPU time.

```bash
python -I -B benchmarks/lifetime/reproduce.py check
python -I -B benchmarks/lifetime/reproduce.py demo ../life-demo
```

The first command checks the installed library and local benchmark files.
The demo trains one kernel and runs four histories with 934,528 events,
3,456 queries at nine ages and 20 choices. Inspect `../life-demo/RESULT.json`.
In this example a change in the physical rule changes the forecast while the
best command stays the same. The full run also tests a change in the best command.

## Follow one owner

| File in the output | What to inspect |
|---|---|
| `learning/receipt.json` | The shared K and two CommonReason interfaces after 900 optimizer updates. The next update is checked across two process boundaries. |
| `lifetimes/receipt.json` | Original and current decisions at nine times, authorized answers, refusals, retained skills and local changes. |
| `workcell/train/life0000/openOut.npz` | Both hypothetical signs, selected probes and the original goal correction from a previous decision. |
| `workcell/train/life0000/resumeTrace.json` | The head at generation 164. The first of two steps has completed. |
| `workcell/cold/life0000/coldTrace.json` | A new process completes the saved program, starts a new one and proposes actions for a new skill. |
| `workcell/cold/life0000/lastTrace.json` | The same life reaches generation 188. The last evaluation uses an independently checked evidence file. |
| `workcell/receipt.json` | All executed actions, error in physical coordinates, regret relative to the best offered action and discrepancies in independent arithmetic. |
| `analysis/checks.out` | JSON covering eighteen controls and interventions per decision. |
| `logs/` | Per-process duration, return code, standard output and standard error. |

Compare the planned sequence and packet across the cold boundary from the output directory.

```python
import numpy as np

with np.load("workcell/train/life0000/resumeOut.npz", allow_pickle=False) as left:
    prefix = left["interruptStep"].copy()
with np.load("workcell/cold/life0000/coldOut.npz", allow_pickle=False) as right:
    np.testing.assert_array_equal(prefix, right["interruptRead"])
    packet = right["interruptResult"][0]
print("program", packet[:14])
print("forecast", packet[14:16])
```

The first 14 numbers encode four register loads and a fire instruction. A separate executor reads the words using the actual interface. The forecast is followed by a 17 × 17 image and an independent background layer. The instrument returns feedback only after an action proposal is issued. Program syntax, the observation format, a two-order search space and the schedule are supplied. Coefficients, sensor bias, register correspondence and operation order must be learned.

## Full profile

From the repository root, run the full cohort to compare against the reference. Reserve 40 GiB, a fresh output directory and time for hours of CPU work. It trains 32 kernels, creates 128 independent personal journals and evaluates two owners in each family for every kernel.

```bash
python -I -B benchmarks/lifetime/reproduce.py full ../life-cohort
python -I -B benchmarks/verify.py lifetime ../life-cohort --example
```

The two initial workcell decisions share a sign-balanced menu before and after a rule change. The three subsequent menus per owner are random. Only these latter 384 choices enter the main comparison of decision policies. The complete episode still includes the earlier measurements, the five-year history, permissions, interventions, the program interruption, the next lesson and retention. `analysis/primary.out` lists every episode and its first failure. `analysis/independent.out` contains the separate check. Each trained kernel is one statistical unit. Reproducing these fixed inputs adds no independent evidence to the original cohort.

## Limits

- An event is a synthetic record with a restricted cue language. The model clock is a counter. This experiment does not measure elapsed years of service, conversation recall or consciousness.
- The active index is bounded. A separate authenticated evidence file grows with history. Access to that file is necessary for many recalls.
- Drivers, handlers, controller and executor are trusted local code running under one user. File handoffs specify information flow without enforcing an operating-system security boundary.
- This run exercises an explicit scenario and a CPU reference configuration. Floating-point results and timings may depend on the host. Fresh owner identifiers, durations and receipt digests are expected to differ.
- If a check fails, keep the directory and inspect the first failing log. Choose another empty directory for a new invocation. Avoid running Python with optimization enabled. The validation programs use assertions.

[Scoring and controls](review/outcomes.py) · [Reference results](../results/README.md#lifetime) · [Three smaller applications](../../examples/README.md)
