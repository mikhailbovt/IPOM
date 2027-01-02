# Why the selected program changes

[IPOM](../../README.md) / [Results](README.md) / One pair

A mechanism can learn to predict motion and still choose different actions
for different people. We can separate those effects by holding the predicted
paths fixed and changing only the information used to rank them.

![Programs A and B minimize distance to different goals on the same map.](../../docs/assets/choice.svg)

The first pair in the [lifetime benchmark](../lifetime/README.md) shares the
same kernel, instrument, starting position and four candidate programs. All four
paths in each panel start at the same point. The solid lines
show two predicted moves per program. The dashed line measures the remaining
distance from the selected endpoint to the goal. Both axes use the same scale.

## From a record to a goal

On day zero each instance receives an explicit decision and reason. On day
1,825 a query asks for that **original** decision. It resolves through a
permitted record in the evidence archive. The application supplies a
[fixed preference rule](../lifetime/workcell/cell.py) that maps these two codes
to an offset from the shared mark. Predicting motion requires learning.
The conversion from a remembered code to a preference is specified by the task.

| Quantity | Owner 1 | Owner 2 |
| --- | ---: | ---: |
| Decision, reason | 1, 3 | 2, 4 |
| Horizontal shift | +0.2000 | −0.2000 |
| Vertical shift | −0.0825 | −0.0275 |
| Predicted cost of A | **0.09491** | 0.15577 |
| Predicted cost of B | 0.11949 | **0.12900** |
| Predicted cost of C | 0.16005 | 0.32584 |
| Predicted cost of D | 0.25508 | 0.36518 |

## Recompute the two decisions

This short calculation replays the ranking from the recorded endpoints.
Round-off in the printed coordinates is below the gap between the two
best options. The full run learns and predicts all four trajectories.

```python
from math import dist

mark = (-0.1342765234, -0.1254956925)
endpoints = {
    "A": (0.0739915170, 0.2276089384),
    "B": (-0.0489306036, 0.2672189872),
    "C": (0.3441558038, 0.2845189727),
    "D": (0.2326835001, 0.4864666160),
}


def select(decision, reason):
    dx = 0.2 * (2 * (decision % 2) - 1)
    dy = 0.055 * (reason - 4.5)
    goal = (mark[0] + dx, mark[1] + dy)
    costs = {name: dist(xy, goal) ** 2 / 2 for name, xy in endpoints.items()}
    return min(costs, key=costs.get), costs


owners = [(1, 3), (2, 4)]
assert [select(*owner)[0] for owner in owners] == ["A", "B"]
assert [select(*owner)[0] for owner in reversed(owners)] == ["B", "A"]
assert round(select(*owners[0])[1]["A"], 5) == 0.09491
```

## Check the recorded intervention

After a [full run](../lifetime/README.md#full-profile), execute from the repository root.

```bash
python -I -B benchmarks/verify.py lifetime ../life-cohort --example
```

The verifier checks the cue records, both goals, identical predicted paths
and the selected commands. The scene is `interrupt`. Indices 0 through 3
correspond to A through D. In `interventions.real` the pair selects A and B.
In `interventions.other` the personal offsets are exchanged and the pair
selects B and A. Removing the offsets altogether (`dropE`) yields B for both.

The same intervention runs on all 64 pairs in three ordinary scenes. The two
owners choose differently in **121 of 192** comparisons. These are repeated
measurements on 32 trained kernels. They show how a specific stored decision
can affect an action under the supplied rule. They do not measure personality
or unrestricted autobiographical recall.
