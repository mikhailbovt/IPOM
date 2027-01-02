# Applying a local change to many alternatives

A panel stores a trainable row for each possible action. An object selects an
ordered pair of actions. Branches can vary the signed strength of the change
and supply entirely different features. Only the operator rows need gradients
across all uses. Features and gains are differentiable as well.

```python
import torch
from ipom import DifferenceBank, Pairs

bank = DifferenceBank(torch.tensor([[[2.0, 0.0], [0.0, 3.0], [1.0, 1.0]]]))
selection = Pairs(3, torch.tensor([[0, 1], [1, 2]]))
features = torch.tensor([[[[3.0, 1.0], [1.0, 2.0]], [[3.0, 1.0], [1.0, 2.0]]]])
scale = torch.tensor([[1.0, 1.0], [-1.0, -1.0]])
result = bank(features, selection, scale)
assert result.tolist() == [[[3.0, 3.0], [-3.0, -3.0]]]
result[:, 0].sum().backward()
again = Pairs.decode(3, selection.encode())
assert torch.equal(bank(features, again, scale), result)
```

For a row bank R, features z, pair (i, j) and gain g, the response is
g times the difference between coordinates i and j of z Rᵀ. This identity
applies only to a linear readout. A nonlinear observation path can precede it.

Store the action count and ordered action vocabulary alongside the byte
vector. Changing the vocabulary or its order requires explicit remapping.
Changing the learned rows requires a new model version. The pair code does
not include the panel version, evidence, gains or the features. Validate
finite inputs and authorization when accepting a request. The inner loop
checks shapes, types and placement. It does not scan the features for NaNs.

The operator bank accepts 2 to 16 actions, float32 or float64. Contiguous
features avoid an extra copy when merging branches with objects. The main
temporary has one scalar per action per branch, object and panel. A few fixed
pairs or very small batches can be faster with direct evaluation.
