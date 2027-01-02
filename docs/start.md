# IPOM · Intervention-Preserving Operator Memory

**0.2.0** · Research software by Mikhail Bovt · Apache License 2.0

## First check the files

Use an independently trusted copy of the verifier or check its SHA-256
against the release record before running it. Supply the trusted SHA-256
of `CONTENTS.json` separately. Run the following command inside the kit
directory, replacing `DIGEST` with the 64 hexadecimal digits.

```bash
python -I -B verify_release.py DIGEST
```

The verifier checks the complete directory, both archives and the equality
of library files in source and wheel. It uses only the Python standard
library. A checksum supplied inside the same untrusted download cannot
establish who sent it.

## See one intervention

Use a new environment with CPython 3.11 or later and an existing compatible
PyTorch installation (2.9.1 to below 3). The reference runs use Python
3.13.15 and CPU PyTorch 2.9.1. Install the wheel offline and extract the
source into a **fresh sibling directory** to keep the kit unchanged.

```bash
python -m pip install --no-index --no-deps ./ipom-0.2.0-py3-none-any.whl
python -m zipfile -e ipom-0.2.0-source.zip ../ipom-work
cd ../ipom-work/ipom-0.2.0
python examples/intervention.py
python scripts/check_guides.py
```

The path and its drawing should change. The light should stay fixed.
Read `README.md` and `docs/architecture.md` in the source directory for
the mechanism and its limits.

## Train a working example

Run these commands from the same source directory. Choose a fresh, writable
data directory for the simulated owner's journal.

```bash
python examples/line/demo.py start ../my-line
python examples/line/demo.py route ../my-line
python examples/line/demo.py finish ../my-line
```

The third command resumes a job begun in a different process. Follow
`examples/line/README.md` to inspect a changed machine, update just the
affected skills and compare the preserved versions. The kit includes no
pretrained models. All examples use local synthetic data.

## Check the complete applications

From the same extracted directory, use a separate destination for this run.

```bash
python scripts/check_applications.py ../local-run
```

Read `docs/reproduction.md` to compare the expected transitions with the
recorded answers and inspect the system manifest.
