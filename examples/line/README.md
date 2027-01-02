# Change one machine on a working line

A batch moves through two machines. Each applies a different transformation to
a pair of coordinates given a scalar control. You have before-and-after readings
for each machine, then just the final positions from two runs of a three-step
process. Which machine ran first? Which controls should you use next? What
should you relearn when one fixture changes?

The answer lives in a journal that survives the end of the Python process.
The only dependencies are the local package and PyTorch. This example trains
on synthetic readings on CPU, with no checkpoint download or network access.
It simulates a single owner. There is no connection to real equipment.

## Run it

Install the package from the source tree as described in the [main guide](../../README.md).
Run these commands from that tree with the same interpreter each time.
Replace `../my-line` with a **new** directory on your data drive.

```bash
python examples/line/demo.py start ../my-line
python examples/line/demo.py show ../my-line
python examples/line/demo.py route ../my-line
python examples/line/demo.py finish ../my-line
python examples/line/demo.py inspect ../my-line
python examples/line/demo.py change ../my-line
python examples/line/demo.py route ../my-line
python examples/line/demo.py finish ../my-line
python examples/line/demo.py show ../my-line
```

- **start** trains the shared kernel and bridge. It then fits two private
  machines and a small lot memory, and learns the order from terminal readings.
  Look for `south, north, north`. The margin reports the difference in mean
  squared error between the two best orders.
- **show** reports the current manifest, effective versions, clocks, remaining
  steps and a meter reading. Save the image and the three identifiers for
  `south`, `offset` and `meter`.
- **route** compares six proposed control sequences on private copies. A
  simulated owner selects the lowest predicted error in each independent lane.
  The chosen inputs enter the real draft. The first operation runs again and
  the process exits with two steps still to do.
- **finish** reopens that prefix and returns a prediction with its evidence
  sources. A second finish cannot issue the same response again. The prediction
  is still an estimate until the equipment supplies an actual measurement.
- **inspect** tests both machines on four new inputs. The fixture has changed.
  Review the error for each machine and the proposed loss of learned profiles,
  output addresses and private state. This command leaves the head untouched.
- **change** repeats the check and approves the expected scope in the simulator.
  It retires the old north rule and order. Eight new north measurements and two
  terminal measurements should produce `north, south, south`. Check the last
  **show** against the first one. The shared image, independent meter and three
  retained versions should be identical. An unchanged version may still have a
  later clock if it ran in the new order.

## How the parts work together

| Component | Learned or supplied behavior | Read the code |
| --- | --- | --- |
| K and Common/Reason | Each lane receives a position, then a request through one shared kernel. The bridge learns six features. | [Training](training.py) |
| Ψ | A local map fits two outputs to those features. Each of 24 lanes represents a different device calibration. | [Local updates](plant.py) |
| C | Both machines are available. The owner searches eight possible length-three words on a separate bounded budget. | [Order search](../../docs/programs.md) |
| A | A lot label selects a correction after one observation per distinct key. | [Offset memory](plant.py) |
| H and W | A private accumulator keeps a running sum. Addresses carry typed public readings and their dependencies. | [Controller](controller.py) |
| E | Each accepted change, input, feedback receipt, prefix and output has a version. | [Continuation](../../docs/life.md) |

During the 640 training steps, each batch contains 16 independent laws. Let
`X` hold the eight support feature vectors and `Y` their measured outcomes.
The learner minimizes error on a ninth pair through the solve
`(XᵀX + 0.01 I) B = XᵀY`. Gradients reach both the bridge and the kernel.
Local maps used in training are discarded. In a personal life the shared
parameters are frozen, and the stations fit a fresh map by successive QR
updates on delayed measurements. The optimizer state stays with each profile.

The [simulator](bench.py) has the hidden laws. The [owner](controller.py)
and [regional handlers](plant.py) do not import it. To replace the simulator,
supply your own numeric observations to the controller, record the issued IDs,
then supply the matching outcomes. Real deployments must verify their sources,
authorize controls explicitly and review the [reset plan](../../docs/relearning.md).
The fixed error threshold, MSE objective and inventory of primitives are design
choices. Independent lane selection assumes no interactions between lanes.

## Files and recovery boundary

`system/` contains the immutable application image. `line.db` belongs to one
owner. Numbered JSON receipts hold the accepted head between commands. Store
them separately from any untrusted database in a real installation. This demo
assumes trusted local files and one writer. If a process stops after a journal
commit but before the next file is recorded, the head check stops the demo.
Reconcile the exact request and stamp with the trusted owner before continuing.
Never infer permission to retry an external action from a missing receipt.

A working directory is tied to its Python, PyTorch, package and driver identity.
Preserve the original build to reopen it. A code change requires a migration.
Do not include private journals or generated images in a package distribution.
