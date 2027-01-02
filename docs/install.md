# Install, verify and recover

Use one Python environment for each release. The CPU reference for this
release was built with 64-bit CPython 3.13.15, PyTorch 2.9.1+cpu and
setuptools 78.1.0 on Windows. Tests used NumPy 2.3.5 and pytest 8.4.2.
The declared dependency range allows other versions. Check numerical behavior
and application contracts on each new environment before carrying data over.

## Runtime identity

IPOM identifies the Python and C++ sources that implement a system. The
manifest covers relative filenames and content, including nested modules.
Version 0.2.0 reads package resources through the Python loader so that
a pure CPU wheel on a ZIP import path and an installation of that same
wheel agree. A regular installation is still required for tools that open
native source files directly.

This check complements the release index. Verify the wheel before importing
it. Keep the installed environment immutable for the lifetime of each
process. Runtime identities are cached. Restart the process after changing
code. Snapshots from earlier releases retain their engine identity.
Keep the original environment available for playback. Opening those snapshots with
a different engine requires an explicit migration.

## From a source directory

From a fresh environment at the root of the source distribution, run

```bash
python -m pip install .
python examples/intervention.py
```

The installer may fetch the build backend and PyTorch. To develop the library
itself, install `python -m pip install -e ".[dev]"` in a separate environment.
These commands assume a package index or a local collection of dependencies.

## From a supplied wheel

The [0.2.0 release](https://github.com/mikhailbovt/IPOM/releases/tag/v0.2.0)
contains a standalone wheel and an offline kit. The kit contains a source ZIP, the pure Python wheel, a content index,
checksums and a standalone verification script. Verify it against a trusted
checksum **before running code from the kit**. The wheel installs the library,
type marker, optional C++ source and license files. Examples, guides, tests and [benchmarks](../benchmarks/README.md)
are in the source ZIP. Extract it into a new directory.

Install the wheel into a fresh environment with a compatible PyTorch already
present. The following commands start next to the wheel. Python, PyTorch and
their dependencies are supplied by the host.

```bash
python -m pip install --no-index --no-deps ./ipom-0.2.0-py3-none-any.whl
python -c "import ipom, torch, importlib.metadata as m; print(m.version('ipom'), torch.__version__, ipom.__file__)"
```

Check that the installed version is `0.2.0` and the path belongs to the
selected environment. The release test uses an offline installer with a
separate target directory on the same CPU runtime. A clean import excludes
other copies of IPOM. No model registry or pretrained weights are needed.

## Verify your environment

Change into the extracted source directory. Use trusted copies of the scripts,
test suite and guides. The guide check runs code from Markdown in a temporary
directory. Examples marked as application fragments depend on objects supplied
by the host. The lifetime and comparison guides read full experiment outputs.
Those blocks are checked for syntax only. Blocks on the same page
run in reading order.

```bash
python scripts/check_guides.py
python examples/intervention.py
python examples/shared_layers.py
python -m pytest -q
```

The last command also needs pytest and NumPy. Use a writable temporary
directory on a drive with adequate space. Point the host's `TEMP`, `TMP`
and `TMPDIR` there before starting Python. If the filesystem lacks support
for hard links, choose an embedded stack for [deployment](manifest.md).
To check the installed wheel on three complete systems, follow the
[application reproduction guide](reproduction.md).
The optional [compiled scan](ordered-scan.md) has separate compiler checks.
It is never compiled automatically when importing IPOM.

## Create an application

1. Select a [kernel and interfaces](architecture.md#which-mechanism-runs).
   Record precision, input order, physical units, frame and the intended tests.
2. Train shared parameters on approved examples. Keep an independent set for
   testing. To measure the effect of a rule, vary it while holding a separate
   control fixed.
3. Bind trusted handlers, their packages and typed ports to a [manifest](manifest.md).
   Admit the release only after a review that exercises the changed mechanisms.
4. Give each owner a separate [life](life.md). Keep the accepted stamp outside
   its journal. Send only authorized outcomes back to the [learner](feedback.md).
5. Try the [working line](../examples/line/README.md) in its own directory. Run
   a partial job, leave the process and resume. Check the evidence after
   changing one machine.

## Recovery

Retain the trusted image digest, accepted stamp, complete private journal,
reviewed code, runtime environment and any referenced [layer files](storage.md).
Keep the full image directory for new deployments. A life stores its own
embedded image blocks. External layers are still required for execution.
A numeric checkpoint alone omits the workspace, dependencies and history.

On restart use the same owner, application, storage profile and engine.
Verify the expected head before editing. If publication may have completed,
look up the original request ID and reconcile the acknowledgement with the
external recipient. Repeating a request never issues a second response.
A local transaction cannot guarantee exactly one physical action in another
system. Protect files and trusted references separately. Python handlers,
directory permissions, source legitimacy, external effects and the durability
of the host filesystem remain the application's responsibility.

The manifest binds engine source bytes, Python and PyTorch versions, OS family,
machine type and byte order. Changing a handler, precision, physical format or
engine can require an explicit migration. [Storage copy](history.md) preserves
an existing compatible history under a supported physical layout. To change a
mechanism, review the affected closure on the intended release. If compatibility
cannot be established, restore the original environment or start a fresh life.
Keep the old evidence available. Never edit identifiers to force a restore.

## Prepare a distribution

From the source root, with a compatible build backend available locally, use
a fresh output location for each attempt. For comparison builds lock the
entire environment and set `SOURCE_DATE_EPOCH` to the same value before
each build. The reference uses 1700000000. The following developer commands
also require the Python `build` frontend.

```bash
python -m build --wheel --no-isolation
python scripts/package_release.py dist/ipom-0.2.0-py3-none-any.whl ../ipom-kit
```

The second command prints the trusted index digest to retain and distribute
separately. Record the verifier's checksum separately as well.
[Opening a kit](start.md) describes verification and a complete first run.
Keep private data and unrelated source files outside the release tree.
Inspect the index before sharing it.
