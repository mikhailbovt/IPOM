# Retiring a learned rule

A program learned under one version of a primitive can give wrong answers after
the primitive changes. A reset returns the selected personal profile to the
approved behavior of the **same image**. It also withdraws affected downstream
profiles. A host supplies its own assessment and reason for the reset.

```python
# Application fragment. Supply the host objects described on this page.
plan = book.plan_reset(stamp, image=digest, regions=("north",))
print(plan.requested, plan.discard)
print(plan.change.removed, plan.change.reset, plan.change.retained)
```

Inspect the full plan against your intent before accepting it. For example, in a
two-station installation where a learned path uses both stations, changing one
station should leave the other station and the independent meter intact.

```python
# Application fragment. Supply the host objects described on this page.
if plan.discard != ("north", "path"):
    raise RuntimeError("unexpected personal profiles in scope")
candidate = book.reset(plan, drivers=drivers, reason="fixture replaced")
outcomes = candidate.check(suite_bytes, test_base_behavior)
if not all(outcomes.values()):
    raise RuntimeError("base behavior failed its shadow review")
receipt = candidate.publish("maintenance-042")
```

The assessment runs on a throwaway copy. Exercise all changed active handlers
and include the independent controls that matter to your application.
A retained handler means its effective version is unchanged. Its previous
**output** or private state may still depend on a changed producer, so check
`removed` (W addresses) and `reset` (private H) separately.

- Keep the accepted stamp with the trusted owner. If the head changed, inspect
  a new plan. A candidate cannot be applied over a different history.
- Finish or explicitly interrupt an active program. Resolve affected pending
  predictions first. Dismissing a question forfeits its training opportunity.
- Issue fresh examples under the new version. Do not reuse historical feedback
  as if it were new evidence. Reacquire primitives before dependent programs.
- A reset preserves history. Use evidence revocation for an invalid source.
  A retired static dependency still prevents reactivation. If the authorized
  base implementation itself must change, stage a reviewed replacement image.
- The journal does not control external side effects. The owner must decide
  whether the base handler may issue any real-world action while recalibrating.
