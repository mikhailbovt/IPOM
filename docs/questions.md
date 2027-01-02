# One question, one reply

[Train two participants](../examples/questions.py) with a single shared
`Kernel`. Common sees eight signs. Reason has an index and a private
modifier. The task supplies only a final binary label for each combination.
One discrete question travels to Common, then one binary reply returns to
Reason. The question does not have a prescribed meaning.

```bash
python examples/questions.py
```

The example prints accuracy with learned questions and with a constant
question. The two evaluations share weights and held-out inputs. This is a
small finite demonstration. A scripted call order supplies the opportunity
to communicate. The participants learn how to use it.

## A participant

`Endpoint(width, observed, incoming, outputs, opening=1, private=0)`
owns input, message and output projections. The caller owns the single
shared kernel. Supply any `seed` and floating-point `dtype` by keyword.
Each participant has its own input, state, and parameters.

1. Call `begin(kernel, x, private=None)` with a matrix of observations.
   The opening scores depend only on those observations. With the default
   opening size, there is one possible acknowledgment and no information.
   The optional private matrix is read after the opening into the local
   state, without a path back to that question.
2. Call `select()` on the returned `SymbolStep` to choose the first maximum
   as one integer per row. In a typed floating-point workspace send
   `step.select().to(x.dtype)[:, None]` alone. Use `read_symbol(value, count)`
   at the receiving port. This rejects fractional, signed-zero, nonfinite
   and out-of-alphabet representations.
3. Call `receive(kernel, state, symbol)` with the **receiving** participant's
   state and an integer vector of the same batch length. Its private state
   interacts with an embedding of the incoming symbol. A shared kernel step,
   local multiplicative interaction and local projection produce the reply
   scores and private continuation.

The alphabet is limited to 65,536 symbols. The information capacity of a
symbol is at most log₂ of the alphabet size in bits. Sending one float64
on a port still costs eight bytes before headers. For a clean experiment,
fix all timing, call counts and batch shapes. Do not transmit logits, hidden
state, evaluation labels, private inputs or random seeds as side channels.

## Training through discrete choices

`select()` has no continuous derivative. During training, call
`alternatives(kernel, state, limit=...)` to obtain results of shape
`[batch, incoming, outputs]` and states of shape `[batch, incoming, kernel.carry_width]`. For a [regional stack](stack.md)
this last dimension includes every layer.
This charges one transition per input symbol per lane. Specify an explicit
limit. The method returns all private alternatives to the trainer. Deploy
only the selected call. No alternative is committed by enumeration.

The example multiplies the conditional probabilities along each complete
path and sums over all question and reply symbols before scoring the final
label. Two auxiliary losses encourage distinct question distributions and
balanced use of the reply alphabet. Neither side sees a target message.
Exact marginalization is practical for this alphabet. For sampled decisions,
see [terminal credit](credit.md).

For an application, register separate [regions](architecture.md) and keep
their carries in the host. Allow only the appropriate producer to write each
address. A single Python caller with references to both private states is
trusted. This API cannot protect against a caller that intentionally routes
information outside the declared channels.
