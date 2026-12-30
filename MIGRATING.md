# Moving to the PyTorch 2.6 names and behavior

There are no aliases: an old name stops compiling. This table grows with every change on the way.

## Names

| Old | New |
|---|---|
| | `torch.io.load_old`, `load_old_bytes`: read files from before this change |
| | `torch.io.load_with_layout`, `load_bytes_with_layout`: state the layout of a file that doesn't |
| `torch.optim.clip_grad_norm(grads, max)` | `torch.optim.clip_grad_norm_(grads, max, ClipOptions {})?` |
| `Adam.update(params, grads)` | `clip_grad_norm_`, then `Adam.step(params, grads)` |
| `Adam.new(params, lr)` | `Adam.new(params, AdamOptions { lr })`; `lr` is 0.001 if left out |
| `opt.lr` | `opt.options.lr` |
| `ADAM_BETA1`, `ADAM_BETA2`, `ADAM_EPSILON`, `bias_correction` | the defaults of `AdamOptions`; `AdamOptions.at_step` |
| `Gpu.train_step(t, loss, lr)` | `Gpu.train_step(t, loss, AdamOptions { lr }, max_norm)` |
| `torch.optim.MAX_GRAD_NORM` | none: give the limit yourself, which was 1 |
| `LanguageModel.train_step(.., batch)`, `Transformer.train_step(.., b)` | one more argument, `max_norm`: `.Some(1.0f32)` does what they did before, `.None` doesn't clip |
| `RmsNorm.new(params, name, width, eps)` | `RMSNorm.new(params, name, [width], eps)`; `eps` is 1.1920929e-7 if left out |
| `LayerNorm.new(params, name, width, eps)` | `LayerNorm.new(params, name, [width], eps)`; `eps` is 1e-5 if left out |
| `Linear.new(params, name, inputs, outputs, bias, rng)` | `Linear.new(params, name, inputs, outputs, rng, bias)`; `bias` is true if left out |
| `Rnn`, `Rnn.new(params, name, inputs, hidden, layers, rng)` | `RNN`, `RNN.new` with the same arguments, then `RNNOptions` |
| `Lstm`, `Lstm.new(params, name, inputs, hidden, layers, rng)` | `LSTM`, `LSTM.new` with the same arguments, then `LSTMOptions` |
| parameters `0.input.weight`, `0.hidden.weight`, `0.input.bias` of both | `weight_ih_l0`, `weight_hh_l0`, `bias_ih_l0`, and a second bias, `bias_hh_l0` |
| `SequenceModel.forward(rnn, tape, x)`, still `[batch, time, width]` | `rnn.forward(tape, x, h0)` also gives and takes states, and has the time first unless `batch_first` |
| `reshape(x, [u64])`, `slice(x, dim, start, len)`, `concat(parts, dim)`, `transpose(x, a, b)` | `reshape`, `narrow(x, dim, start, len)`, `cat(parts, dim)`, `transpose`, with `i64` for sizes, dimensions and `start`, so that they can be negative; `len` stays `u64` |
| `cross_entropy_skipping(x, y, skip)` | `cross_entropy(x, y, CrossEntropyOptions { ignore_index: skip })`. When every target is skipped, the loss is NaN instead of a failure |
| `Activation`, matched by every case | it also has `SoftplusUpTo { threshold }`, and `Op.Embedding` a `padding` |
| `t.softplus(x, beta, threshold)?` | `t.softplus(x, beta, threshold)`, which can't fail now |
| `each_batch` of `WindowLoader` and `PairLoader` | it can also fail with `std.tasks.Cancelled`, where it used to return early as if the epoch had ended |
| `torch.nn.TransformerConfig`, `Decoder`, `Encoder`, `Memory`, `LanguageModel`, `HeadKind`, `FeedForward`, `MoE`, `Experts`, `Positions`, `NormOrder`, `NormKind`, `AttentionMask`, `sample`, `next_input`, `most_likely` | the same names in `torch.models`, a new package to add next to `torch.nn`. Parameter names don't change, so saved files load as before |
| `torch.nn.MultiHeadAttention` | `torch.models.Attention`, with rotary positions, shared key and value heads and a cache. `torch.nn.MultiheadAttention` is PyTorch's |
| `torch.nn.Transformer`, `Transformer.new(params, name, source_vocab, target_vocab, pad, config, rng)` | `torch.models.Seq2Seq`, the same arguments. `torch.nn.Transformer` is PyTorch's, which takes and gives vectors |
| `Linear` and `Embedding` fields, private | public, with PyTorch's names: `linear.weight`, `linear.bias`, `embedding.weight`, `embedding.padding_idx` |

## Behavior with the same names

| What | Before | Now |
|---|---|---|
| `Linear` weight | `[inputs, outputs]` | `[outputs, inputs]`, as in PyTorch |
| `Linear` starting values | normal weights, zero bias | uniform within `1/sqrt(inputs)`, both. The layers inside `LanguageModel`, `Decoder` and `Transformer` start as before |
| `RNN` and `LSTM` starting values | normal weights, zero bias | uniform within `1/sqrt(hidden)`, all of them, also inside a `LanguageModel` |
| `LSTM` weights | input gate, forget gate, output gate, candidate | input gate, forget gate, candidate, output gate, as in PyTorch |
| `relu` of NaN | 0 | NaN |
| `softmax` over a row of minus infinity | zeros | NaN. Attention still gives zeros to a query that can see nothing |
| A parameter that the loss didn't use | a gradient of zeros, and `Adam` kept moving it | an empty gradient, and `Adam` leaves it alone and counts its steps separately |
| Clipping | by `max / norm`; a NaN norm changed nothing | by `max / (norm + 1e-6)`, at most 1; a NaN norm makes every gradient NaN |
| `LoaderOptions` without `shuffle` | shuffled | **in order**: write `shuffle: true` for training. Nothing fails if you forget |
| `Transformer.loss` and `train_step` for a batch of only padding | failed | the loss is NaN |
| Dropout at a rate of 1 | failed | zeros |
| `true` in an attention mask | keep, in `MultiHeadAttention`'s `AttentionMask` and `Memory.keep` | the same in `torch.models`. In `torch.nn.MultiheadAttention`, the Transformer modules and their `key_padding_mask`, `true` **hides**, as in PyTorch. Moving a mask from one to the other without turning it round fails nothing |
| Attention defaults | GELU, normalization first, dropout 0, inner width `4 * width` (`TransformerConfig`) | the same in `torch.models`. `torch.nn`'s Transformer modules have PyTorch's: ReLU, normalization after, dropout 0.1, inner width 2048 |

## Weights saved by PyTorch

`torch.nn.MultiheadAttention`, the Transformer modules and `Transformer` have PyTorch's parameter
names. Save a model's `state_dict` with `safetensors.torch.save_file(model.state_dict(), path)`,
build the same module here under the name in front of its parameters, and load it:

```blood
let model = torch.nn.Transformer.new(mut params, "transformer", mut rng, options)
torch.io.load_with_layout(mut params, "transformer.safetensors", .OutputsInputs)?
```

`.OutputsInputs` says that the file's linear weights are PyTorch's `[outputs, inputs]`; a file from
`safetensors.torch` doesn't say it, so `torch.io.load` refuses its square matrices.

## Saved files

Files from before `Linear` changed hold its weights the other way round. `torch.io.load` refuses
them: by the shapes, or with `CheckpointError.Unmarked` if they are square. To convert one, build its
model and:

```blood
torch.io.load_old(mut params, "old.safetensors")?
torch.io.save(params, "new.safetensors")?
```

Files with an `RNN` or `LSTM` (then `Lstm`) from before this table, marked or not, have the old parameter names. `load`
and `load_with_layout` refuse them; `load_old` turns their weights if needed, reorders the gates, and sets
the second bias to 0. The converted network computes the same.

For a file that PyTorch wrote without its `"format": "pt"` mark, state the layout:
`torch.io.load_with_layout(mut params, path, .OutputsInputs)`.

`char_lm --load-old FILE --save FILE --steps 0` does this for its own files.

New files are marked with a version, so `load` can refuse what it would misread. Versions of this
library from before the mark don't look at it: don't open new files with them.
