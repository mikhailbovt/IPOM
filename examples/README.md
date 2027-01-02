# Examples

From the root of the [installed source distribution](../docs/install.md), use
`python examples/intervention.py` or replace the file name with any entry in
the first column. The single-file examples use local, synthetic data. Some
train small networks. Every example runs on CPU.

| File | What to inspect |
| --- | --- |
| [intervention.py](intervention.py) | The affected path changes while a light that reads a fixed lamp stays the same. |
| [streaming.py](streaming.py) | A partial token block resumes with the same context. |
| [depth.py](depth.py) | Two bridges use one stack and separate multilayer carries. |
| [questions.py](questions.py) | A learned question changes the utility of a binary reply. |
| [menu.py](menu.py) | One observation is used for an entire menu of requests. |
| [outcome.py](outcome.py) | Two hard moves receive a final cost. |
| [inquiry.py](inquiry.py) | A prospective measurement has a cost and an expected benefit. |
| [calibrate.py](calibrate.py) | A joint observation law reveals a change that individual sensors miss. |
| [alternatives.py](alternatives.py) | Independent hypothetical changes share one parent. |
| [parcel.py](parcel.py) | A revoked measurement invalidates a dependent action. |
| [withdrawal.py](withdrawal.py) | An association can survive withdrawal of a different, overlapping key. |
| [deployment.py](deployment.py) | A release changes one estimator and preserves its neighbor. |
| [shared_layers.py](shared_layers.py) | Two sessions share layer files on disk and hold separate tensors in memory. |
| [lifetime.py](lifetime.py) | An earlier rule comes back while newer observations remain. |
| [learning.py](learning.py) | Outcomes arrive after the predictions and in reverse order. |
| [sequence.py](sequence.py) | A learned program resumes at its next step. |
| [decide.py](decide.py) | Correcting an unchosen control can change which plan should win. |

## Run a complete application

| Application | Try it |
| --- | --- |
| [Directory](registry/README.md) | Change a report, resolve a disagreement and withdraw the last source. |
| [Optical bench](optics/README.md) | Recalibrate a drive and interrupt an exposure before emitting commands. |
| [Working line](line/README.md) | Compare routes through two machines and upgrade a station. |

Each starts from generated data and uses the installed package in several
processes. Use a new directory for each example.

### Follow the working line

[Change one machine on a working line](line/README.md) combines a trainable
shared representation, private calibration, association memory, program
selection, branching, source tracking, interruption and a local change.
It creates a persistent directory. Reserve a fresh destination and use the
same installed version for the entire exercise.
