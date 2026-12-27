# Architecture

[IPOM](../README.md) / Architecture · [API](api.md) · [Run the intervention](../examples/intervention.py)

IPOM treats a computation as a change to an explicit state. A module can read an
object, update its own memory and propose a new value for another module to use.
Keeping the old state makes it possible to ask which effects depend on one edit.

## What an intervention preserves

In the [example](../examples/intervention.py), a motion module reads velocity and a
lighting module reads a lamp. Both also read the same context. We form the context
once, fork the state and reverse velocity in the fork.

![Fixed context fans out to two private graphs. The first proposes a path, the second a lighting value. Both proposals belong to one snapshot.](assets/round.svg)

For module $m$, let $R_m$ contain **every** input it reads, including shared context.
Let $H_m$ be its private recurrent state and $A_m$ its fast associations. One call is

$$
(y_m, H'_m, A'_m) = F_m(W^v[R_m], H_m, A_m; \theta_m).
$$

Two deterministic calls with the same weights, private states and reads have the
same output. An edit outside $R_m$ therefore leaves this module's result unchanged
in this round. A third module reading the new path in a later round can still respond
to the edit. The guarantee follows the actual data dependencies.

**Timing matters.** Changing velocity before forming the context can affect lighting
through the kernel. Reusing an old path after changing velocity can hide an effect.
The caller controls which steps to rerun. A fork holds existing values fixed until a
step explicitly replaces them.

The [timing test](../tests/test_model.py) runs the same change in two orders.
Both forks end up with identical velocity and lamp inputs.

| When velocity changes | Context read by lighting | Expected lighting output |
| --- | --- | --- |
| After token ingress | Original | Identical to the baseline |
| Before token ingress | Recomputed from the changed velocity | Can differ from the baseline |

The broader research question is whether a learned operator retains its meaning
across representations. If $B$ translates between two representations and $T$
and $U$ are corresponding edits, a useful test is

$$
B(T(x)) \approx U(B(x)).
$$

Check the intended effect and the preservation of independent properties separately.
An operator that always returns its input passes only the preservation check.
The reference tests establish structural properties. Semantic transfer requires
a task, trained weights and independent evaluation.

## Where state lives

| Component | Scope | What changes it |
| --- | --- | --- |
| Shared kernel $K$ | One per model | Its stream consumes token IDs and projects a workspace slot into context. |
| Workspace $W$ | One snapshot per branch | A commit publishes named slots with a producer, origin and revision. |
| Recurrent state $H$ | Kernel and each module separately | Stream transitions and regional ticks. |
| Fast associations $A$ | One matrix per module and batch lane | A committed module round applies one delta update. |
| Capsule $C$ | A trainable operator with fixed input and output coordinates | Its parameters belong to the model. The operator writes only the declared coordinates. |

Model parameters live in PyTorch modules. Per-call state lives in the returned
snapshot. An application can advance two states with the same model without mixing
their recurrent activations or fast memories. Changing the shared parameters by
training affects both. Keep weights fixed when comparing hypothetical branches.

## Three timescales

### 1. Token stream

The kernel freezes context $c$ at the start of a block. In each stream layer, a
gated feed-forward network produces $u_t$ from a normalized input. Two low-rank
linear maps give the coefficients of a diagonal affine recurrence.

$$
\begin{aligned}
u_t &= \mathrm{SwiGLU}(\mathrm{LayerNorm}(x_t+c)) \\
a_t &= \sigma(U_a V_a u_t), \qquad b_t = U_b V_b u_t \\
s_t &= a_t \odot s_{t-1} + b_t, \qquad y_t = s_t + u_t .
\end{aligned}
$$

Coefficients depend on the input and fixed context. The current layer's previous
stream state enters only through the affine transition. Two successive transitions
compose in chronological order as

$$
(a_2,b_2) \circ (a_1,b_1) =
(a_2 \odot a_1,\ b_2 + a_2 \odot b_1).
$$

The [two scans](../src/ipom/core/scans.py) use this identity. The serial scan takes
linear work and depth. The inclusive parallel reference takes $O(T\log T)$ work
and $O(\log T)$ composition depth inside a block of length $T$. Floating-point
grouping can differ. The tests compare outputs and derivatives with tolerances.

The kernel uses the embedding weights again to project normalized stream outputs
to logits. Position $t$ sees the token at $t$ and its causal prefix. For next-token
training, shift the target by one position.

### 2. Regional ticks

At a block boundary, Common receives the mean of the last stream layer's outputs
if it is active. Every active region reads the **previous** regional tensor.
Let $E_r$ contain the edges into $r$ with both endpoints active. An edge
$e=(s,r,j)$ uses the source's affine output port $P_s$, a projection $W_j$
shared by all edges on channel $j$, and a learned scalar gate.

$$
m_r = \sum_{e=(s,r,j) \in E_r} \sigma(\alpha_e) W_j P_s(h_s) .
$$

Each cell combines its previous state, projected messages, a workspace read and
an event. A sigmoid gate interpolates between the old state and a bounded candidate.
Two graph edges take two ticks to traverse. The separate shared context path is
also visible in the [kernel](../src/ipom/core/native.py).

The default block spans 32 tokens. A flush closes a shorter block. An unfinished
block carries its context, workspace view, accumulated output, token count and
active region names into the next call. The block cannot change participants partway
through. Inactive regions keep their state and their cells do no work.

### 3. Module rounds

The [modular model](../src/ipom/model.py) uses the same numerical primitives at two
levels. One kernel supplies shared context. Each [private module](../src/ipom/module.py)
has its own stream, Common and Reason cells, bridges, capsule and fast memory.

1. The caller declares the active modules. The model checks names, required slots,
   memory limits and read/write conflicts before calling any of them.
2. Each module reads its named input and the pinned context. It recalls from its
   old matrix, runs its stream, exchanges Common/Reason messages once and proposes
   a slot value and new private state.
3. The caller may inspect the proposal or discard it. A commit against the exact
   input snapshot returns a new snapshot with all the proposed changes.
4. A dependent reader can now use the new value. A rejected proposal has advanced
   neither the public slots nor the selected modules' memories.

Registration order fixes parameter initialization and trace order. Reordering the
same active names does not change the result. Two writers to a single address or
a writer paired with a different reader of its destination require separate rounds.
A single module may replace its own input using the old value.

## Fast associations and local operators

[Fast memory](../src/ipom/associative.py) holds a matrix $A$ per batch lane.
A read projects $Aq$ with no output bias, so an empty matrix recalls exactly zero.
After the module computes its proposal, the candidate write uses a bounded key
$k$ and a value $v$ encoded from that proposal.

$$
A' = (1-\alpha)A + \eta(v-Ak)k^\top .
$$

The encoders bound the key norm by one and each value coordinate by one in
absolute value. For a fixed key and value, a difference between two old matrices
is right-multiplied by $(1-\alpha)I-\eta k k^\top$. Its eigenvalues lie in
$[0,1-\alpha]$ when $0 \leq \eta \leq 1-\alpha$. The write therefore cannot
amplify that difference in Frobenius norm. Nonorthogonal keys can still interfere.
The default limit is 256 writes per module. Hitting that limit raises an error
before the next write.

A [capsule](../src/ipom/core/components.py) gathers selected coordinates,
applies a trainable network and scatters the replacements into its input.
Coordinates outside the write set are copied exactly. These are coordinates of
the **operator's input tensor**. A learned bridge before the operator can mix
many features. At the workspace level the unit of replacement is a whole slot.

## Reference dimensions

| | Modular `IPOM` | Standalone `NativeCore()` |
| --- | --- | --- |
| Stream width / layers / rank | 16 / 1 / 4 | 32 / 2 / 8 |
| Regional graph | Shared Common plus private Common ↔ Reason per module | Common ↔ Code, Science and Visual |
| Workspace port / vocabulary | 16 / 64 | 16 / 64 |
| Trainable parameters | 8,218 shared + 12,860 per module | 92,248 |
| Association matrix | 16 × 8 per module per lane | Available as a separate primitive |

The two columns are alternative constructors. The counts exclude state and integer
index buffers. The modular model with two modules has 33,938 parameters.

For each batch lane, the modular kernel carries 80 floating-point values. Each
module adds 16 stream values, 32 regional values and 128 association values.
Each populated workspace slot adds 16 more. With $M$ modules and $S$ slots,
one snapshot therefore holds $80 + 176M + 16S$ floating-point values per lane.
This counts tensor elements only. It excludes model weights, metadata, other
live snapshots, saved gradients and temporary buffers.

## Scope

This is a small, differentiable, in-memory reference. Routing is explicit.
A branch represents a hypothetical computation and gives its new slots the
`imagined` origin. The caller supplies observations and decides which proposals
to keep. Persistence of evidence, concurrent writers, automatic routing,
personalized learning policies, pretrained modules and task-specific input or
output codecs are outside this package.

[API and runnable examples →](api.md)
