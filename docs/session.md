# From an observation to a replaceable action

A session coordinates one owner and a batch of independent examples. A
region declares roles and a revision. A call assigns actual addresses to
those roles. The session checks the schema, the reader or writer, the
required packages, the number of active packages and the availability of
inputs before calling any handler. A handler receives copies of its declared
inputs and its previous private carry. It must be a pure function.

See [the example](../examples/parcel.py) for learning and intervention.

## Require a live history

When a command spans several calls, a fresh activation may produce a plausible
action even after a withdrawal has erased the command. Reserve separate addresses
for the parts of the command. Require them when issuing the final call.

```python
from ipom import Call

finish = Call("reader", {"input": "trigger"}, {"out": "decision"}, resume_from=("first", "second"))
```

During binding, the session checks that the region can read both addresses
and that their current versions are ancestors of its own private carry.
The entire round fails with `ipom.MissingContext` before any handler runs
if the history is missing, incomplete or invalidated. The handler receives
only its ordinary inputs and carry. The history check reads metadata and
does not deliver the observations again. A valid all-zero carry can pass.
Life records the requested names on an accepted round.

Omit `resume_from` for a call that may start fresh. An empty tuple, duplicate
names or a requirement on a stateless region is invalid. The host decides
which calls must resume and how to treat an unavailable continuation. These
checks establish dependencies, including transitive ones. They cannot
certify order, completeness of an application protocol or learned use of
every input. Verify those separately for each task.

## One round

1. Use `Access` to declare each address. Pick either a real input or a set
   of permitted writers. A schema identifies quantity, unit, reference
   frame, representation revision, vector width and floating-point type.
   Address keys are Python identifiers. The entity belongs to that address.
2. Bind a `Region` to a callable with `session.install`. List every permanent
   learned source in `support`. Register the source identifiers with
   `session.cite` or `session.observe` first. The application is responsible
   for verifying evidence, package contents and compatibility.
3. Use `session.prepare(calls)` on a sequence of calls. A proposal can be
   previewed. Commit it once or discard it. Use `session.run(*calls)` to
   combine both operations. A round has no intermediate public writes.
   A conflict involving a direct input, a transitive ancestor or two writes
   rejects the round. Use distinct addresses for successive stages.
4. Read a copy with `session.read`. Use `session.explain` to see all sources,
   participating package versions and ancestor addresses. A receipt records
   the requested regions, their hard dependency closure and the committed
   revision. The closure includes dependencies that were merely required.
   Handlers are invoked only for explicit calls.
5. Use `session.imagine("trial", sensor=new_value)` to explore a possible
   observation. Both a modified input and the results of subsequent rounds
   are imaginary. Other records keep their original attribution. Discard a
   branch with `cancel()`. To publish a real observation, acquire separate
   evidence and supply it to the parent session. No merge operation exists.
6. Replace a region by specifying `replaces=old_version` and a new version.
   Its previous outputs, transitive descendants, dependent private carries
   and hard dependents are invalidated. Reinstall dependent regions only
   after review. A revoked source cannot be cited or observed again.
   Any change of a parent revision makes its branches and proposals stale,
   even if their fields would have been unaffected.

## Local fitting

`LocalMap` uses a private observation and command bridge with a shared
`Kernel`. It appends a constant coordinate to the observations, evaluates
the two causal transitions and concatenates Common, response, projected
Reason and a bias coordinate. Calling `fit` solves a ridge regression with
the supplied penalty on all coordinates. Autograd can propagate through
this solve into the shared operator and training data. Call `detached()`
on the resulting estimate to keep a separate copy for inference. Use a
strictly positive penalty large enough for the conditioning and precision
of the design. For the reference examples use CPU float64.

## Boundary of the contract

The application establishes the proper mapping from roles to entities.
This layer does not decide which parcel an ambiguous request describes.
Code sharing the process is trusted. Closures must not change a parameter,
store hidden state or invoke external effects. Change learned behavior by
installing an immutable new version. Write authorization cannot protect
against arbitrary Python code that mutates other objects. There is no
concurrent writer, external output commit or durable evidence store in
`Session`. Calls are synchronous. Check the current revision before serving
a late answer. Private carry is passive between successful calls. Replacing
an input can invalidate that carry. Use new event addresses if the sequence
must retain every prior input. Bound the number of addresses and regularly
measure the cost of retaining full ancestor sets.

## Evaluate alternatives together

[Calibrating two gauges](../examples/alternatives.py) demonstrates a reduction
over rows that must stay inside each alternative. Open sibling sessions and call
`run_alternatives(branches, call, max_rows=6)` to evaluate one round. Add more
calls as positional arguments for a simultaneous coalition. The return value is a
tuple of ordinary receipts in branch order. Read the scores, then cancel each
branch in a `finally` block. A real action is a separate decision.

- Use distinct names, one parent revision and the same declared calls. The combined
  row count is the batch width times the number of alternatives. Supply a budget
  appropriate to the available device. The session capacity still limits the
  active dependency closure in each round.
- A mapped function sees the usual batch of rows from one branch. PyTorch
  `vmap` hides the alternative axis, so a sum over batch rows never becomes a
  sum over worlds. Each region must either have prior carry everywhere or
  nowhere. Each branch retains its own lineage, invalidations and state.
- Use pure, tensor-only operations. Avoid randomness, host-side tensor tests,
  `.item()`, data-dependent shapes and side effects. Validate inputs at ingress.
  Unsupported handlers raise an error. Call ordinary `branch.run` explicitly
  when you need per-branch control flow.
- A failed handler, permission check or invalid output prevents the round in
  every branch. This guarantee assumes a single synchronous owner and excludes
  arbitrary side effects, resource exhaustion and process termination. Branches
  are transient. They cannot commit changes to their parent or create evidence.
- Mapping can change floating-point evaluation order. Compare against separate
  calls on the intended hardware and check the decision boundary. Measure both
  runtime and peak memory before choosing a group size.

A mapped kernel returns the finite-value checks from each affine scan along with
its results. The coordinator rejects the entire group before staging any writes
if any branch failed any scan check. A later operation cannot mask a numerical
failure by replacing the final value. Ordinary calls check immediately.
