# Replace one drive on an optical bench

Six candidate settings, a moving target and two imperfect drives. Which
setting will get a beam closest to its target? First learn how the drives
respond. Then replace one of them, inspect what changed and shut down
halfway through a new exposure.

## Run it

Use the [installed package](../../docs/install.md) and the root of the source
distribution. Choose a fresh directory whose parent exists. The CPU trains
a small representation on generated data during the first command. Each
command is a separate process.

```bash
python examples/optics/demo.py start ../optics
python examples/optics/demo.py show ../optics
python examples/optics/demo.py finish ../optics
python examples/optics/demo.py check ../optics
```

- `start` fits a new instrument, takes an exposure and replaces the red
  drive. Look for `red` and `science` under `reset`. A program depends on
  the drive it calls. Blue should give exactly the same readings on its
  monitoring points. The final exposure has two steps left.
- `show` verifies the journal against a receipt, opens a draft and prints
  the program and its remaining length. Closing the draft leaves no new row.
- `finish` restores that exact prefix, runs the remaining steps and emits
  three register values and a trigger for each of 16 lanes. This process
  uses only the journal, pending receipt and installed code. You can move
  `fixture.json` aside for this step. Put it back before checking.
- `check` confirms that the recorded outgoing commands match the committed
  workspace, then runs them in the simulator. Inspect the predicted and
  measured positions and the maximum absolute error across coordinates.
  In this fixture a useful target is an error below 0.01 in bench units.
  A second `finish` is deliberately rejected.

## Follow the computation

| Component | Responsibility |
| --- | --- |
| [response.py](response.py) | Train a shared kernel and Common/Reason bridges on pairs of positions and actions. Subtract the prediction for a resting drive. |
| [observing.py](observing.py) | Choose eight exercises for each drive from a pool of 24. Commit forecasts before accepting measurements. |
| [regions.py](regions.py) | Declare access rights. Fit personal response maps, a bank of sensor offsets, an instrument interface and a three-step program. Track the target and draw a 23 × 23 beam over a separate background. |
| [station.py](station.py) | Compare six possibilities in temporary branches. Commit one real prefix. Resume the program and release the final packet. |
| [rig.py](rig.py) | Generate synthetic measurements and execute a closed register language. Only the simulator knows the actual physical coefficients. |
| [demo.py](demo.py) | Act as the operator. Move observations, receipts and commands between the program and the simulator. |

The program learner tests orders of known operations against two observed
endpoints. The planner compares a finite menu. The interface translates a
three-component signal. These choices define a small, measurable experiment.
The renderer, spot locator and instruction grammar are supplied by the
application. No network, real devices or pretrained files are used.

## State and trust

The journal holds the installed system, observations, learned state and
current execution. Receipts pin a local position for a single trusted
operator. The filesystem is shared in this example. A real deployment
must protect its receipts independently and keep evaluator data out of the
actor's environment. The simulator's output file is outside the journal
transaction. Replaying a release against a physical device would require a
separate delivery protocol.

Keep the package, runtime and source files fixed while continuing an
exposure. The image binds the implementation of the application drivers.
Use a different directory for a new experiment.
