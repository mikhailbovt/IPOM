# Align measurement spaces

Two instruments can report compatible shapes and disagree about directions,
scale or origin. A reversible mistake can even cancel over a round trip.
`PairedBridge` fits both directions and requires a second set of paired
measurements for approval.

```python
import torch
from ipom import PairedBridge, Schema

camera = Schema("position", 2, "pixels", "optics")
coil = Schema("offset", 2, "volts", "pickup")
points = torch.tensor(
    [
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [0.2, 0.3],
        [0.8, 0.2],
        [0.4, 0.7],
        [0.7, 0.9],
    ],
    dtype=torch.double,
)
# An instrument supplied these independently paired readings.
readings = torch.tensor(
    [
        [0.5, 0.1],
        [0.5, -0.3],
        [0.7, 0.1],
        [0.7, -0.3],
        [0.56, 0.02],
        [0.54, -0.22],
        [0.64, -0.06],
        [0.68, -0.18],
    ],
    dtype=torch.double,
)

bridge = PairedBridge.fit(
    camera,
    coil,
    points[:4],
    readings[:4],
    anchors=(points[4:], readings[4:]),
    evidence="bench-4",
    tolerance=1e-10,
    max_condition=100.0,
)
query = torch.tensor([[0.3, 0.2]], dtype=torch.double)
response = bridge(query, source=camera, destination=coil)
assert torch.allclose(response, torch.tensor([[0.54, -0.02]], dtype=torch.double))
print(bridge.report)
```

The example uses synthetic data. The application must verify that each pair
refers to the same physical event. For each direction the source matrix
is augmented with a column of ones. The fit uses a reduced QR factorization
and a triangular solve. The anchors never enter either solve. At least
width + 1 linearly independent augmented rows are required in each space
for both splits. The current profile rejects duplicated rows, including
overlap between the fit and the independent anchors.

The application chooses a maximum condition number for both observed
designs, both anchor designs and each fitted linear part. The reported
condition is the worst of the four designs. The absolute error limits apply
to each coordinate of both directions on both splits in their declared
units. Choose commensurate units before applying one tolerance. An ill-posed
or inaccurate fit raises `Misalignment`.

Use two distinct schemas with equal widths and the same floating-point
precision on CPU. Directions and versions are mandatory at each call.
Compute is differentiable with respect to the input. Calibration is a
separate, detached step. The bridge is an affine estimate over the observed
domain. A new law or coordinate frame requires its own evidence.

Keep the input pairs, provenance, approval and reference digest. A deployed
copy needs only `bridge.to_bytes()` and the trusted `bridge.digest`.
Use `PairedBridge.restore(raw, expected=reference)` to load that exact copy.
A new digest supplied by an untrusted sender cannot authenticate a replacement.
The report contains the identity of the observations, scores and thresholds.
It cannot establish the independence or correctness of a physical experiment.

For an end-to-end transfer test, transform an input and execute in the
destination space. Separately execute in the source space and transform the
outcome. Compare each path to fresh external measurements. Report who
actually executed the operation and what data was available at the time.
