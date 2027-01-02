# Reproduce the applications

[Install the package](install.md) in a dedicated environment. Use the matching
source directory from the release kit and an empty sibling location. You need
write access to its parent. No training data or model download is involved.

```bash
python scripts/check_applications.py ../local-run
```

Use the Python interpreter of the environment with the wheel installed.
The test launches a separate process for each action, including inspections
and deliberately rejected operations. Each process uses the same interpreter,
ignores Python environment overrides and disables user site packages. Keep a
failed run for inspection and choose another name on the next attempt.

## Read the records

Each application has a JSON transcript with the actions in order. Look at
the operation **before** the first wrong answer, then at its sources, job
identifier and position. Ordinary inspections and rejected actions must leave
all owner files unchanged. The last file, `result.json`, appears only after
the three checks have completed.

| Application | Observable change | What must survive |
| --- | --- | --- |
| [Directory](../examples/registry/README.md) | The two reports disagree, one goes away and finally both are gone. The district follows 4 → 0 → 3 → 0. | The neighbor's district stays 2. Cancelling an imagined move preserves both original witnesses. |
| [Optical bench](../examples/optics/README.md) | A red drive changes. Its calibration and the learned order are replaced. The last exposure resumes with two steps left. | Blue gives identical monitoring outputs. The resulting commands are checked on 16 simulated lanes with maximum coordinate error below 0.01. |
| [Working line](../examples/line/README.md) | Two jobs straddle a fixture replacement. The final machine changes from north to south. | The base image, meter reading and personal versions of the unaffected regions remain identical. A repeated finish is rejected. |

The bench continuation starts with only a journal and the accepted receipt
in its directory. The simulator fixture is copied in **after** the command
has been issued. The programs run under the same local user account. File
selection illustrates the data contract and provides no OS-level isolation.

## Inspect the system

`line/system/manifest.ipom` is the binary [system manifest](manifest.md).
The digest in `result.json` refers to those exact bytes. The script loads
the image with the expected digest and writes a readable `manifest.json`
beside the transcripts. Inspect the environment, versions, dependencies,
port schemas and activation limits. JSON is for inspection. Keep the original
manifest and blocks to load the system.

Personal learning happens under this fixed base. Compare the two `show`
records at the beginning and end of `line.json`. A later clock may be valid
even for a skill whose version stayed unchanged. To resume the application,
also retain its journal and numbered receipts. Keep a trusted copy of the
expected head separate from storage in a real deployment.

The checks concern three small synthetic systems, each with a fixed training
recipe. They test a particular installation and its state transitions. They
give no population estimate, relative ranking or assurance that an arbitrary
region acquires the right behavior. Changing the problem calls for a new
test with held-out inputs, causal controls and an independent scorer.
