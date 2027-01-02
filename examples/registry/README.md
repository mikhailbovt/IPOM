# When one witness changes a report

Two sources say Orchid is in town 1. One reports a move to town 2. Should a
directory immediately return the new district? What if the old witness then
withdraws the report? Here the directory declines to settle a disagreement.
One remaining report is sufficient.

## Run it

[Install the package](../../docs/install.md) and start in the source distribution.
Use a new directory whose parent exists. Each command starts a new process.

```bash
python examples/registry/demo.py start ../directory
python examples/registry/demo.py move ../directory
python examples/registry/demo.py withdraw ../directory
python examples/registry/demo.py clear ../directory
python examples/registry/demo.py show ../directory
```

| Action | Town | District | Pine's district | Reason |
| --- | ---: | ---: | ---: | --- |
| start | 1 | 4 | 2 | Two matching reports support Orchid. |
| move | 0 | 0 | 2 | The reports disagree. |
| withdraw | 2 | 3 | 2 | The old witness withdraws. |
| clear | 0 | 0 | 2 | Neither witness has a current statement. |

Zero in the reply is a refusal. In the input, a presence bit distinguishes
the first town from an absent report. The first command also prints an
imagined relocation to district 3. Cancelling the branch leaves both original
statements intact. `show` can be run after any step. It computes answers in
a draft, discards it and leaves the generation unchanged.

## What learns

[training.py](training.py) trains three pairs of bridges over one shared
kernel from scratch. They interpret a two-word request, resolve reports,
and choose a town or district as the reply. All elementary training examples
and all nine words are visible in the file. The learner sees no moving record.
The directory is a small closed language.

[register.py](register.py) declares the regions, schemas and rights.
The selector opens the ports of one organization. The resolver combines
two reports. A fourth, deterministic region reads the current map.
The learned reply uses the result and the request. The reports, map and
questions live in the workspace. A change to a report requires no gradient step.

[demo.py](demo.py) provides the inputs and checks the released answer.
Inspect `sources` after a withdrawal. A notice of absence is itself an
observation. It must be distinguishable from the earlier withdrawn claim.

Keep the journal and numbered receipts together in a trusted local directory.
The receipt pins the image and the exact position. It cannot detect rollback
of the entire directory. Run one command at a time with the same application
source, package and runtime. Use a fresh path to repeat the exercise.
