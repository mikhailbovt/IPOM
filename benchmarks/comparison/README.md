# A paired comparison of learned operators

[IPOM](../../README.md) / [Benchmarks](../README.md) / Operator comparison

Which operator can learn an unseen mechanism, revise one cause without disturbing a second one and apply a new rule after a restart? This experiment compares six small learners with two ways to store experience. It also checks when an explicit solver can do the job.

## Run

Use the [reference environment](../README.md#reference-environment) on 64-bit
Windows. This harness reads peak memory through the Windows process API.
Run from the repository root on a data drive.

```powershell
python -I -B benchmarks/comparison/compare.py check
python -I -B benchmarks/comparison/compare.py full ../comparison-output
python -I -B benchmarks/verify.py comparison ../comparison-output
```

The first command checks the source inventory, runtime and seeds. Reserve
36 GiB of free space and allow several hours on CPU for the second command.
It generates synthetic problems and trains every learner locally, without
downloading examples or weights. Choose a fresh directory for each run.
If a step fails, keep the output and inspect its last error in `logs`.
The final command compares the resulting records to the [reference](../results/README.md#operator-comparison).

## What is paired

| Axis | Conditions |
|---|---|
| Model | IPOM, a single neural operator, a causal Transformer, two routed MoE sizes and an SSM |
| Budget | Comparable parameter count in one series, comparable forward multiply-accumulates in a training example in the other |
| Memory | The learner's own path, then the same regularized readout on each learner's own features |
| Training | 32 starts per configuration, 960 Adam steps, batches of 16 problems with eight demonstrations and one query each |
| Evaluation | 256 worlds in each of two new physical families, two related questions per world |
| Controls | Analytic solver, nearest example, mean response, empty state and eight interventions in IPOM |

Each start shares the same task stream across learners. The two expert variants compare total and nominal active parameters. Matching the number of parameters and matching the work of a forward calculation are separate experiments. Actual backward cost, memory traffic, active routes and throughput can differ. Both trained memory paths are evaluated. The analytic control is given a useful fixed feature class.

## One complete case

1. Learn three local laws from observations. Choose between two physical continuations and save the independent branch.
2. Receive observations of a change in just one law. Revise affected predictions and preserve the independent response.
3. Restore the saved state in a new process without repeating the lessons.
4. Acquire a fourth law and compose a longer sequence of operations.

A case succeeds only if the predictions, consequential choices, local revision, retention and new composition all pass. A prediction component has tolerance 0.15 after division by one plus the absolute reference value. A physical cost gap above 0.02 requires the better action. A material edit also requires improvement over the previous prediction. See the [scoring code](review/evaluation.py) for the full test, including boundary cases.

## Read the evidence

| Path under the output directory | Contents |
|---|---|
| `resources/geometry.out` | Observed forward and backward products and parameter shapes |
| `training/config.json` | Seed streams, widths, optimizer settings and fixed update count |
| `training/recount.out` | Initial and restored states, predictions and positive controls checked by a second implementation |
| `evaluation/recount.out` | Cases by method, start and family, measured costs and model interventions |
| `evaluation/episodes.npz` | Joint success and first failure per case, including unsuccessful trials |
| `statistics/primary.json` | Paired effects, intervals and sign-flip counts |
| `RESULT.json` | Independently checked comparisons and separation of the training and evaluation triples |

Read all 20 comparisons by running the following code from the output folder.

```python
import json
from pathlib import Path

report = json.loads(Path("RESULT.json").read_bytes())
for pair, row in report["contrasts"].items():
    mean = 100 * row["total"] / 32768
    low, high = [100 * v / 32768 for v in row["interval"]]
    print(f"{pair:32} {mean:+6.2f} pp   [{low:+6.2f}, {high:+6.2f}]   {row['direction']:+d}")
```

The sign is IPOM minus the named alternative. Direction +1 or −1 requires passing controls, consistent family direction, a sign-flip test at 0.05/20 and an entire corrected percentile interval beyond a five percentage point margin. Zero indicates insufficient evidence for that decision. It does not establish equivalence. The sign-flip calculation covers all 2³² assignments under its symmetry assumption. The bootstrap uses 65,536 draws of whole starts and paired worlds within families. The two related questions stay together.

## Limits

The task uses simulated operators, explicit task boundaries and trusted local code. The learners are small and the two physical families share the same input and output conventions. The benchmark does not establish superiority on general language, multimodal tasks or a new scale. Repeating the fixed streams verifies computation on those streams. It adds no independent test worlds. Data generators and judges are inspectable, so these seeds should be treated as disclosed in future work.
