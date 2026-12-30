# torch

Tensors, reverse-mode automatic differentiation, and named parameters. Every other `torch.*`
package builds on this one. It uses no files, threads or C code (`caps: []`).

| Type | Role |
|---|---|
| `Tensor` | a row-major array: `shape`, and `data` in `f32` or `packed` in another `Dtype` |
| `Dtype` | how a tensor stores its numbers: `F32` (the default), `F16`, `BF16`, `Q8_0`, `Q4_0` |
| `Params` | a model's trainable tensors, each with a unique name |
| `Tape` | records operations and computes gradients |
| `Var` | the number of one value on a tape |
| `Activation` | elementwise functions such as `Gelu` and `Silu` |
| `Cache` | what a sequence model remembers between calls |
| `WindowBatch`, `PairBatch` | training batches, made by `torch.data` and used by `torch.models` |
| `ShapeError` | the one way an operation fails: shapes that don't fit, or a stored type it can't use |

## Gradients

```blood
let params = torch.Params.new()
let w = params.add("w", torch.Tensor.from_vec([2, 1], [0.5f32, -1.0f32])?)
let t = params.tape()
let x = t.leaf(torch.Tensor.from_vec([1, 2], [3.0f32, 4.0f32])?)
let y = t.matmul(x, w)?
let loss = t.sum(y)
t.backward(loss)?
assert t.value(loss).data[0] == -2.5f32
assert t.grad(w).to_vec() == [3.0f32, 4.0f32]
```

A tape borrows its parameters, so they can't change while it exists. To update them, give up the
tape with `torch.Tape.into_param_grads(move t)` and pass the result to an optimizer.
`torch.Tape.backward_params(move t, loss)` does both at once, faster and in less memory, because it
frees each value and gradient after its last use. Read the loss from the tape first.

## Three kinds of tape

- `params.tape()` computes each value as you record it, for predictions and tests.
- `params.training_tape(seed)` does the same with dropout on; a seed always drops the same elements.
- `params.graph(seed)` is lazy: it checks and records shapes only, for another executor such as
  `torch.cuda` to run. `Tape.ops` gives it the recorded `Op`s. `Tape.run` computes it on the CPU with the
  caller's `Products`, the service that multiplies matrices, as `torch.threads` does.

## Shapes

Tensors are row-major. `add`, `sub` and `mul` broadcast both ways, as in PyTorch: shapes are lined up at
their last dimensions, and those of size 1 or missing repeat. `matmul` works on the last two
dimensions, broadcasts the ones before, and takes a 1-D tensor as a row on its left or a column on its
right.

A dimension can be negative, to count from the end. `reshape` works out one size given as -1.
`softmax(x, dim)` uses the last dimension unless told otherwise, `cat` the first. `sum` and `mean`
add up everything; `sum_dims(x, [0, 2], true)` and `mean_dims` take the dimensions and whether to keep
them with size 1.
`embedding(table, ids, padding_idx)` gives the padding's row no gradient, and
`softplus(x, beta, threshold)` gives `x` itself where `beta * x` is above the threshold, through the
activation `SoftplusUpTo`. Both work on a lazy tape too.

```blood
let t = torch.Tape.new()
let column = t.leaf(torch.Tensor.from_vec([2, 1], [10.0f32, 20.0f32])?)
let row = t.leaf(torch.Tensor.from_vec([3], [1.0f32, 2.0f32, 3.0f32])?)
let table = t.add(column, row)?
assert t.value(table).data == [11.0f32, 12.0f32, 13.0f32, 21.0f32, 22.0f32, 23.0f32]
let totals = t.sum_dims(table, [-1])?
assert t.value(totals).data == [36.0f32, 66.0f32]
```

`cross_entropy(logits, targets, CrossEntropyOptions { .. })` has PyTorch's `weight`, `ignore_index`,
`reduction` and `label_smoothing`. Targets are class numbers, not probabilities. If every row is
ignored, the mean is NaN. A `reduction` of `.None`, or a `weight`, records operations per row or per
different weight, so it is slower.

NaN isn't hidden. A NaN means something broke, so it should reach the loss, not turn into a normal
number on the way. Tested for relu, leaky relu, GELU (exact and tanh), SiLU, Mish, softplus, tanh,
sigmoid, softmax and the cross-entropy loss: they give NaN where PyTorch 2.6 does, on the CPU and on
the GPU. That covers these operations, not everything.

`softmax` over a row of nothing but minus infinity gives NaN, as in PyTorch. Attention in
`torch.models` gives zeros to a query whose keys are all padding.

## Storage types

All arithmetic is in `f32`. A tensor can still be *stored* in fewer bytes:
`t.to_dtype(.BF16, false)?` and back with `t.to_f32()`. `F16` and `BF16` take half the memory;
`Q8_0` and `Q4_0` keep blocks of 32 numbers with one scale, as GGUF files do, in about a quarter
and an eighth. `Q4_1`, `Q5_0`, `Q4_K` and `Q6_K` can be read but not written.

Matrix products read stored weights as they are, with an AVX2 dot product for the 8- and 4-bit
types; every other operation gets a decoded copy. `Params.store_as` converts the weights that
`Tape.weight_uses` says products read. Stored weights can't be trained: `backward` fails with
`ShapeError.Stored`. `Cache.with_dtype(.BF16)` keeps a model's cached keys and values in half
precision.

## Writing a layer

A layer is a struct of `Var`s. Its constructor adds tensors with `Params.add_random`, `add_uniform` and
`Params.add_full`, which respect `Params.blank()` (shapes only, for weights that a file will fill
in). Its `forward` takes `mut t: torch.Tape`. A layer that keeps state between calls reads it with
`Cache.next_held` and hands on the new state with `Cache.keep`, in the same order.

## Files

- `tensor.blood`, `params.blood`, `activation.blood`, `cache.blood`, `batch.blood`: the types above
- `autograd.blood`: `Tape`, `Op`, shape checks and `backward`
- `shapes.blood`: broadcasting, negative dimensions, and what is built from other operations
- `losses.blood`: `cross_entropy`
- `execute.blood`: how the CPU computes each `Op` and its gradient
- `attention.blood`: how the CPU computes `causal_weights` and its gradient
- `kernels.blood`: the SIMD loops, and which matrix products go to `gemm.blood`
- `lanes.blood`: `exp`, `tanh`, `erfc` and sums 8 at a time, which activations, softmax, the loss
  and elementwise operations use
- `products.blood`: `Products`, the service that multiplies matrices, and its one-thread layer
- `gemm.blood`: the packed, cache-blocked matrix product used for all but small products
- `dtype.blood`: `Dtype`, and encoding and decoding each type
- `storage.blood`: which operations read which parameters, and `Params.store_as`
- `packed.blood`: matrix products on stored weights
