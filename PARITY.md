# bloodytorch and PyTorch 2.6

This compares every public name in bloodytorch with PyTorch 2.6.0. It was first written for the version of 28 December 2026. Every change it proposed is **done**, as marked below. Where a row still says how that version differed, its *Done* line says what changed. [What still differs](#what-still-differs) lists what is left. [`MIGRATING.md`](MIGRATING.md) has the old and new names.

**Evidence.** PyTorch's side comes from the [2.6 docs](https://docs.pytorch.org/docs/2.6/) and from running 2.6.0+cu124. bloodytorch's side comes from reading its code and running the same inputs. PyTorch's source was not read.

**Statuses**

- **same**: the probes agree. `matmul`, the activations, `softmax`, `Adam` and `clip_grad_norm_` have permanent tests against PyTorch; every other "same" is provisional until its tests exist.
- **done**: was different, and matches now.
- **different**: can be made to match. The D number points to the proposed change.
- **can't match**: Blood or this library's design rules it out. The closest form is given.

**Totals, before any change.** The shared items take 56 rows: 15 same, 33 different and 8 that can't match. There are 21 differences to decide on.

## Decisions

| | Question | Recommendation |
|---|---|---|
| 1 | Which missing arguments of shared items should be added? | Those that change results. Leave the ones listed under [Missing arguments](#missing-arguments) as gaps. |
| 2 | PyTorch builds its encoder and decoder from `TransformerEncoderLayer` and `TransformerDecoderLayer`. Here the blocks are private. Make them public? | Yes. The encoder and decoder can't match without them, and the code already exists. *Done:* they are public in `torch.nn`. |
| 3 | Where do non-PyTorch models go? | A new package, `torch.models`. *Done.* |
| 4 | Keep old names such as `Rnn` as aliases? | No. Rename them, so there is one name for each thing. |
| 5 | What should attention give when every position is padding? PyTorch gives NaN or finite values, depending on the call. | Match its two documented paths: NaN with `need_weights=True`, zeros without. Don't copy its inference shortcut, which gives NaN again. *Done,* and checked against PyTorch 2.6 in training mode. |
| 6 | Should `train_step` still clip? | Only if asked, through a `max_norm` option that is off by default. The examples would ask for 1, so they train as before. |

## Differences

Speed costs marked *measured* come from this machine, on one core. The others are estimates.

### Would change results without an error

**D1. `Linear` weight layout.** Here `[in, out]`; PyTorch `[out, in]`.
- *Change:* store `[out, in]` and multiply with `Tape.matmul_transposed`.
- *Breaks:* every saved model; `torch.hub`'s GPT-2, Llama and GGUF loading; which layout quantized weights use; the output-layer rule in `storage_types`; code that reads weights by position.
- *Risk:* a square weight has the same name and shape in both layouts, so an old file would load wrongly without an error. See D20.
- *Speed, measured:* forward and backward together take 0.83 to 1.19 times as long as before the change, depending on shape. Layers that widen get slower and layers that narrow get faster. The worst is 512x64x1000, at 1.19. Forward alone takes 1.00 to 1.08 times as long.
- *Speed for one row, as in cached generation, measured:* 1.7 to 2.5 times slower on layers of 262,144 weights or more. Sending one-row products to the unpacked loops fixes this: they then run 3.6 to 7 times faster than before the change. I'd include that fix.
- *Done,* with the one-row fix. All 14 x 50,257 logits of distilgpt2 match PyTorch 2.6 within 0.0001, on values up to 105.

**D2. `Linear` initialization.** Here the weight is normal with standard deviation `1/sqrt(in)`, and the bias is 0. In PyTorch both are uniform within `±1/sqrt(in)`, so the weight's standard deviation is 1.7 times smaller.
- *Breaks:* results for a given seed. Saved models are unaffected. *Speed:* none.
- *Done* for `Linear` itself. The layers inside this library's models keep their earlier starting values.

**D3. Clipping.** `Adam.update`, `LanguageModel.train_step`, `Transformer.train_step` and `Gpu.train_step` always clip to a norm of 1. PyTorch never clips unless asked.
- *Change:* remove `Adam.update` and `MAX_GRAD_NORM`. Training code calls `clip_grad_norm_` itself (decision 6).
- *Breaks:* anything that relied on it: `char_lm`, `reverse`, both benchmarks and several training tests. *Speed:* slightly faster without clipping.
- *Done:* every `train_step` takes `max_norm`, and `.None` doesn't clip.

**D4. `clip_grad_norm`.** PyTorch scales by `max_norm / (norm + 1e-6)`, capped at 1. Here it is `max_norm / norm`. If the norm is NaN, PyTorch makes every gradient NaN; here they are left alone, which hides the problem.
- *Change:* rename to `clip_grad_norm_`, use PyTorch's formula, and add `norm_type` and `error_if_nonfinite`.
- *Breaks:* clipped results in about the sixth digit. *Speed:* none.
- *Done.*

**D5. Parameters that a step didn't use.** PyTorch skips them and counts steps for each parameter. Here they keep moving on old momentum, on both CPU and GPU. This affects `MoE` experts that no token chose.
- *Change:* give unused parameters no gradient, and keep a step count for each.
- *Breaks:* `MoE` training results; code that expects a gradient of zeros. *Speed:* none, or faster.
- *Done:* such a parameter has an empty gradient. On the GPU, where every expert runs, `Tape.add_gate` marks the ones that no token chose.

**D6. NaN and minus infinity.**
- `relu(NaN)` is NaN in PyTorch and on this library's GPU, but **0 on its CPU**.
- `softmax` of a row of minus infinity is NaN in PyTorch, but zeros here.
- `softmax` of a row containing NaN is all NaN in PyTorch and on this library's CPU. **On its GPU the NaN becomes 0 and the rest look normal.** This is a bug whatever we decide about parity.
- *Change:* match PyTorch on both devices. Attention keeps zeros for fully padded rows (decision 5), so padded training isn't harmed.
- *Breaks:* code that calls `softmax` on a fully masked row. *Speed:* estimated under 1%.
- *Done,* also for `exp` on the GPU, which hid NaN in most activations, and for `MoE`, which dropped NaN tokens. `need_weights=True` comes with D16.

**D7. LSTM gate order.** The four parts are stored as input, forget, **output, candidate** here, and as input, forget, **candidate, output** in PyTorch.
- *Change:* reorder. *Breaks:* saved LSTMs; the converter swaps the parts. *Speed:* none.
- *Done.*

**D8. Transformer defaults.** Here GELU, normalization first, dropout 0, inner width `4 * width`. PyTorch: ReLU, normalization last, dropout 0.1, inner width 2048.
- *Change:* the PyTorch-named modules get PyTorch's defaults. `TransformerConfig` moves to `torch.models` and keeps its own.
- *Breaks:* code that builds `Encoder` or `Transformer` with defaults.
- *Done:* `torch.nn`'s `TransformerLayerOptions` and `TransformerOptions` have PyTorch's defaults, and `torch.models.TransformerConfig` keeps its own.

### Would change names, arguments or shapes

**D9. Broadcasting.** `add`, `sub` and `mul` need the right side to equal the left's last dimensions. PyTorch broadcasts both ways, including empty tensors.
- *Breaks:* nothing; more inputs are accepted. *Speed:* none for today's shapes, which keep their loop.
- *Done.* On the GPU the new shapes run as existing operations, untested.

**D10. `matmul`.** No 1-D inputs, and no broadcasting of batch dimensions, except a 2-D right side.
- *Breaks:* nothing. *Speed:* none for today's shapes.
- *Done.*

**D11. Shape operations.** PyTorch accepts these, and this library fails: transposing a dimension with itself, `cat` with an empty 1-D tensor, `softmax` over 0 columns or a scalar. It also takes a dimension for `softmax`, `sum` and `mean`, negative dimensions, and `-1` in `reshape`.
- *Change:* accept them. `slice` becomes `narrow` and `concat` becomes `cat`. *Breaks:* callers of the old names.
- *Done,* with the names `narrow` and `cat`. Dimensions for `sum` and `mean` are in `sum_dims` and `mean_dims`.

**D12. `cross_entropy`.** With no rows to count PyTorch gives NaN; here it fails. PyTorch also takes a single row or extra dimensions, and `weight`, `ignore_index`, `reduction` and `label_smoothing`.
- *Change:* add these and merge in `cross_entropy_skipping`. Targets are `u64`, so PyTorch's default `ignore_index` of -100 becomes `None`.
- *Breaks:* callers of `cross_entropy_skipping`; code that relies on the failure for a batch of only padding.
- *Done.* `cross_entropy_skipping` is gone: `CrossEntropyOptions { ignore_index }` does its work, also on the GPU. Class probabilities as targets are not supported.

**D13. `Adam` arguments.** Only `lr`, with no default. PyTorch: `lr` 0.001, `betas`, `eps`, `weight_decay`, `amsgrad`, `maximize`. It rejects a negative `lr` and an empty parameter list.
- *Change:* `AdamOptions` with those names and defaults, on CPU and GPU. *Breaks:* every `Adam.new` and `Gpu.train_step` call. *Speed:* none with defaults.
- *Done.* `betas` are `f64`, because `1 - 0.999` in `f32` is off in the fifth digit.

**D14. Layer arguments.**
- `Linear`: `bias` defaults to true; accept 1-D input and 0 inputs.
- `Embedding`: ids of any shape, and `padding_idx`.
- `LayerNorm`: `eps` defaults to 1e-5; several dimensions; optional weight and bias.
- `RMSNorm` (now `RmsNorm`): `eps` defaults to 1.1920929e-7; several dimensions; optional weight.
- `Dropout`: `p` defaults to 0.5, and 1 is allowed.
- `Softplus`: `beta` and `threshold`.
- *Breaks:* constructor calls, and the name `RmsNorm`. *Speed:* none.
- *Done.* `Tape.softplus` has `beta` and `threshold`; the activation `Softplus` has the defaults. `padding_idx` and a `threshold` below 20 also work on a lazy tape, and so on the GPU: the `Embedding` operation leaves out the padding's gradient, and the activation `SoftplusUpTo` has the threshold. Not added: `max_norm`, `norm_type`, `scale_grad_by_freq` and `sparse` of `Embedding`.

**D15. `RNN` and `LSTM`** (then `Rnn` and `Lstm`).
- Names are `weight_ih_l0`, `weight_hh_l0`, `bias_ih_l0`, `bias_hh_l0`, not `0.input.weight`. There are two biases, not one, which doubles how fast the bias learns.
- Initialization is uniform within `±1/sqrt(hidden)`.
- Input is `[time, batch, width]` unless `batch_first`. It may also be unbatched, or have a batch of 0.
- The result includes the final states, and starting states can be passed in.
- Add `nonlinearity`, `bias`, `dropout` and `bidirectional`.
- *Breaks:* saved models (the converter sets the second bias to 0, giving the same outputs) and all callers. *Speed:* one more addition per time step, estimated under 3%.
- *Done,* on the CPU and on the GPU, where every option is tested. `Lstm` is now `LSTM`. A bidirectional network is refused as the body of a `LanguageModel`.

**D16. `MultiheadAttention`** (then `MultiHeadAttention`).
- One `in_proj_weight` of `[3 * width, width]` and `in_proj_bias`, not separate `query`, `key` and `value`. Separate weights only with `kdim` or `vdim`.
- Input projections start Xavier uniform. Biases start at 0.
- `true` in a padding mask means **ignore**; here it means keep.
- Returns the attention weights too, by default. `attn_mask` is an argument. Accepts unbatched input and a source of length 0. Time comes first unless `batch_first`.
- Rotary positions, shared key and value heads, and caching aren't in PyTorch, so that version moves to `torch.models`.
- *Breaks:* saved models, `torch.hub`, all callers. *Speed:* one wide product replaces three, estimated even. Averaging the weights costs extra, only when they are asked for.
- *Done:* `torch.nn.MultiheadAttention`, with `MultiheadAttentionOptions` for the constructor's arguments, and `AttentionOptions` for those of `forward`. Masks are `AttnMask.Hide` (boolean) or `AttnMask.Add` (float), `[queries, keys]` or `[batch * heads, queries, keys]`. The weights come after dropout, averaged or per head. Files that PyTorch 2.6 saved load by name, and give its outputs, weights and gradients in 14 settings, on the CPU and the GPU. The old version is `torch.models.Attention`, with `AttentionMask`.

**D17. Encoder and decoder.** `Encoder` and `Decoder` include learned positions and input dropout. PyTorch's `TransformerEncoder` and `TransformerDecoder` don't.
- Names become `layers.0.self_attn...`, `linear1`, `linear2`, `norm1`, `norm2`, `norm3`.
- The final normalization is optional and off by default. Every layer starts as a copy of the same one.
- *Breaks:* saved models and callers. The GPT-style `Decoder` moves to `torch.models`.
- *Done:* `TransformerEncoderLayer`, `TransformerDecoderLayer`, `TransformerEncoder` and `TransformerDecoder`, with PyTorch's names, defaults and masks (`SequenceMasks`). The stacks take the layers' arguments, not a layer, and `norm: true` for the final norm. The old ones are `torch.models.Encoder` and `torch.models.Decoder`.

**D18. `Transformer`.** Here it includes embeddings, positions, an output layer and token handling. PyTorch's takes vectors and returns vectors, always has final normalizations, and starts every matrix Xavier uniform.
- *Change:* `torch.nn.Transformer` becomes PyTorch's. The current one moves to `torch.models` as `Seq2Seq`.
- *Breaks:* `reverse`, its tests and saved models.
- *Done:* `torch.nn.Transformer`, with `TransformerOptions` (`d_model` 512, `nhead` 8, 6 and 6 layers), `encoder.norm`, `decoder.norm`, Xavier uniform matrices, and `generate_square_subsequent_mask`. Its PyTorch files load and give PyTorch's outputs and gradients. The old one is `torch.models.Seq2Seq`.

**D19. Loading PyTorch files.** `load` reads only `.safetensors`. `.pt` files can be read one tensor at a time, but not straight into a model.
- *Decided:* `load` stays `.safetensors` only, and says so when given a `.pt` file. This is a gap: such files have to be converted in Python.

**D20. Old checkpoints.** Follows from D1, D7 and D15 to D18.
- *Change:* a converter program and an explicit `load_old`. `load` always means PyTorch's layout. New files carry a version mark.
- *Done:* files are marked, and `load` refuses an unmarked file that holds a square matrix. `load_old` turns linear weights around, and `load_with_layout` lets the caller state the layout of an unmarked file. The converter is `load_old` followed by `save`.
- *Limit:* versions from before the mark ignore it, so they would misread a new file.

**D21. Loader defaults.** `shuffle` is on here and off in PyTorch's `DataLoader`. PyTorch's `batch_size` is 1 by default; here it is required.
- *Change:* use PyTorch's defaults, and have the examples ask for shuffling. *Breaks:* code that relies on default shuffling, without an error.
- *Done.*

## Shared with PyTorch

### Operations

| bloodytorch | PyTorch 2.6 | Arguments and shapes | Formula and edge cases | Status |
|---|---|---|---|---|
| `Tape.add`, `Tape.sub`, `Tape.mul` | [`torch.add`](https://docs.pytorch.org/docs/2.6/generated/torch.add.html), [`sub`](https://docs.pytorch.org/docs/2.6/generated/torch.sub.html), [`mul`](https://docs.pytorch.org/docs/2.6/generated/torch.mul.html) | [Broadcasting](https://docs.pytorch.org/docs/2.6/notes/broadcasting.html) only to the right side; no `alpha` | `[4]+[3,4]`, `[3,1]+[1,4]` and `[2,0]+[0]` fail here | done: D9 |
| `Tape.scale` | `tensor * number` | same | same | same |
| `Tape.matmul` | [`torch.matmul`](https://docs.pytorch.org/docs/2.6/generated/torch.matmul.html) | No 1-D, no batch broadcasting | Inner size 0 gives zeros, and `0 * NaN` is NaN, in both | done: D10 |
| `Tape.matmul_transposed` | `a @ b.T` | `b` must be 2-D | same | same |
| `Tape.transpose`, `Tensor.transpose` | [`torch.transpose`](https://docs.pytorch.org/docs/2.6/generated/torch.transpose.html) | No negative dimensions; `Tensor.transpose` also needs them in order | The same dimension twice fails here | done: D11 |
| `Tape.reshape` | [`torch.reshape`](https://docs.pytorch.org/docs/2.6/generated/torch.reshape.html) | No `-1` | A wrong count fails in both | done: D11 |
| `Tape.narrow` (was `slice`) | [`torch.narrow`](https://docs.pytorch.org/docs/2.6/generated/torch.narrow.html) | Same order: `dim, start, length` | Length 0 works, and past the end fails, in both | done: D11 |
| `Tape.cat` (was `concat`) | [`torch.cat`](https://docs.pytorch.org/docs/2.6/generated/torch.cat.html) | `dim` required; PyTorch defaults to 0 | An empty 1-D part fails here; an empty list or scalars fail in both | done: D11 |
| `Tape.sum`, `Tape.mean` | [`torch.sum`](https://docs.pytorch.org/docs/2.6/generated/torch.sum.html), [`mean`](https://docs.pytorch.org/docs/2.6/generated/torch.mean.html) | No `dim` or `keepdim` | Empty: 0 and NaN in both | done: D11 |
| `Tape.softmax`, `softmax_rows` | [`F.softmax`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.functional.softmax.html) | Last dimension only | 0 columns, scalar | done: D6, D11 |
| `Tape.cross_entropy`, `CrossEntropyOptions` | [`F.cross_entropy`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.functional.cross_entropy.html) | `[rows, classes]` only | Nothing counted; NaN and infinite logits agree; a bad target fails in both | done: D12 |
| `Tape.layer_norm` | [`F.layer_norm`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.functional.layer_norm.html) | `eps` required, last dimension only, weight and bias required | Variance divides by `n`; constant rows, NaN and empty batches agree | done: D14 |
| `Tape.rms_norm` | [`F.rms_norm`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.functional.rms_norm.html) | As above, and weight required | `eps` inside the root in both; zeros with `eps` 0 give NaN in both | done: D14 |
| `Tape.dropout` | [`F.dropout`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.functional.dropout.html) | Rate required; 1 fails here | Same scaling, `1/(1-p)`; outside 0 to 1 fails in both; other random values | done: D14 |
| `Tape.embedding` | [`F.embedding`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.functional.embedding.html) | Table before ids, the reverse of PyTorch; ids 1-D only | Empty ids work, and a bad id fails, in both | done: D14 |
| `Tape.mask` | [`masked_fill`](https://docs.pytorch.org/docs/2.6/generated/torch.Tensor.masked_fill.html) with minus infinity | One entry per element | `true` keeps here and fills in PyTorch | different: kept as a low-level operation. The modules of D16 to D18 take PyTorch's masks, where `true` hides |
| `dot` | [`torch.dot`](https://docs.pytorch.org/docs/2.6/generated/torch.dot.html) | same | A wrong length traps here and raises in PyTorch | same |

### Activations

`Activation` is the enum behind all of these, `Activation.apply` runs one on a number, and `Tape.activate` on a tensor. Outputs and gradients were compared at NaN, 0, -0, ±infinity, ±10000, ±60 and 3, and differ only where noted.

| bloodytorch | PyTorch 2.6 | Default | Edge cases | Status |
|---|---|---|---|---|
| `Relu`, `Tape.relu` | [`ReLU`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.ReLU.html) | none | same | done: D6 |
| `LeakyRelu` | [`LeakyReLU`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.LeakyReLU.html) | 0.01 by name; required in the enum | same | same |
| `Elu` | [`ELU`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.ELU.html) | 1 by name; required in the enum | Gradient at NaN: NaN here; 1 or NaN in PyTorch, depending on the tensor's size | same |
| `Gelu` | [`GELU`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.GELU.html) | exact, as PyTorch's `approximate='none'` | same | same |
| `GeluTanh` | `GELU(approximate='tanh')` | not applicable | same | same |
| `Silu` | [`SiLU`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.SiLU.html) | none | same | same |
| `Mish` | [`Mish`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.Mish.html) | none | same | same |
| `Softplus` | [`Softplus`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.Softplus.html) | No `beta` or `threshold` | same with PyTorch's defaults | done: D14 |
| `Tanh`, `Tape.tanh` | [`Tanh`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.Tanh.html) | none | same | same |
| `Sigmoid`, `Tape.sigmoid` | [`Sigmoid`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.Sigmoid.html) | none | same | same |
| `Identity` | [`Identity`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.Identity.html) | none | same | same |

### Modules

| bloodytorch | PyTorch 2.6 | Arguments | Parameters and initialization | Formula and edge cases | Status |
|---|---|---|---|---|---|
| `Linear`, `Linear.new`, `Linear.forward` | [`Linear`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.Linear.html) | `bias` required | same | 1-D input fails here; 0 rows work, and a wrong width fails, in both; 0 inputs trap here | done: D1, D2, D14 |
| `Embedding`, `Embedding.new`, `Embedding.forward` | [`Embedding`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.Embedding.html) | `padding_idx`; no `max_norm` | `weight`, `[count, width]`, normal with deviation 1 in both | 1-D ids only | done: D14 |
| `LayerNorm`, `LayerNorm.new`, `LayerNorm.forward` | [`LayerNorm`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.LayerNorm.html) | `eps` required, one dimension | `weight` 1 and `bias` 0 in both | same | done: D14 |
| `RMSNorm`, `RMSNorm.new`, `RMSNorm.forward` | [`RMSNorm`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.RMSNorm.html) | As above | `weight` 1 in both | same | done: D14 |
| `Dropout`, `Dropout.new`, `Dropout.forward` | [`Dropout`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.Dropout.html) | Rate required, below 1 | none | On for training tapes, as `train()` and `eval()` | done: D14 |
| `RNN`, `RNN.new`, `RNN.forward`, `RNNOptions`, `Nonlinearity` | [`RNN`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.RNN.html) | `layers` required | same | same: compared for every option, with gradients | done: D15 |
| `LSTM`, `LSTM.new`, `LSTM.forward`, `LSTMOptions` | [`LSTM`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.LSTM.html) | `layers` required, no `proj_size` | same | same, as above | done: D7, D15 |
| `MultiheadAttention`, `MultiheadAttention.new`, `MultiheadAttention.forward`, `MultiheadAttentionOptions`, `AttentionOptions`, `AttnMask` | [`MultiheadAttention`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.MultiheadAttention.html) | Options structs; no `add_bias_kv`, `add_zero_attn`, `is_causal` or float `key_padding_mask` | same names, shapes and starting values | same, with PyTorch's weights: masks, a query with no key, no keys, unbatched | done: D6, D16 |
| `TransformerEncoderLayer`, `TransformerDecoderLayer`, `TransformerLayerOptions`, `SequenceMasks` | [`TransformerEncoderLayer`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.TransformerEncoderLayer.html), [`TransformerDecoderLayer`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.TransformerDecoderLayer.html) | Options structs; activation is a `torch.Activation`; no `is_causal` | same | same, as above, with both norm orders | done: D8, D17 |
| `TransformerEncoder`, `TransformerDecoder` | [`TransformerEncoder`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.TransformerEncoder.html), [`TransformerDecoder`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.TransformerDecoder.html) | The layers' arguments, not a layer; `norm: true`, not a module; no `enable_nested_tensor` or `mask_check` | same, every layer a copy of the first | same, without the inference shortcut | done: D17 |
| `Transformer`, `TransformerOptions`, `Transformer.generate_square_subsequent_mask` | [`Transformer`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.Transformer.html) | Options struct; no `custom_encoder` or `custom_decoder` | same, Xavier uniform | same, as above | done: D8, D18 |

### Optimizer

| bloodytorch | PyTorch 2.6 | Arguments | Formula and edge cases | Status |
|---|---|---|---|---|
| `Adam`, `Adam.new`, `Adam.step`, `Adam.steps` | [`Adam`](https://docs.pytorch.org/docs/2.6/generated/torch.optim.Adam.html) | `AdamOptions`, with the same names and defaults | Same steps, also with NaN and for unused parameters | done: D5, D13 |
| `clip_grad_norm_`, `ClipOptions`, `NonFiniteNorm` | [`clip_grad_norm_`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.utils.clip_grad_norm_.html) | `max_norm`, `norm_type`, `error_if_nonfinite`; no `foreach` | same | done: D4 |

### Tensors, gradients, data and files

| bloodytorch | PyTorch 2.6 | How they compare | Status |
|---|---|---|---|
| `Tensor`, `ShapeError` | `torch.Tensor`, exceptions | `f32` arithmetic only. Failures are typed values, not exceptions | can't match: other dtypes are storage only |
| `Tensor.zeros`, `Tensor.full` | [`zeros`](https://docs.pytorch.org/docs/2.6/generated/torch.zeros.html), [`full`](https://docs.pytorch.org/docs/2.6/generated/torch.full.html) | same | same |
| `Tensor.from_vec` | [`torch.tensor`](https://docs.pytorch.org/docs/2.6/generated/torch.tensor.html) with `reshape` | A wrong count fails in both | same |
| `Tensor.randn` | [`randn`](https://docs.pytorch.org/docs/2.6/generated/torch.randn.html) | Extra `std_dev`. Same distribution, other values for a seed | can't match: other random generator |
| `Tensor.rank`, `numel` | `Tensor.ndim`, [`numel`](https://docs.pytorch.org/docs/2.6/generated/torch.numel.html) | same | same |
| `Dtype`, `Tensor.to_dtype`, `Tensor.to_f32` | `torch.dtype`, `Tensor.to` | Chosen at run time, but only for storage | can't match: closest form is the current one |
| `Var`, `Tape`, `Tape.new`, `Tape.leaf`, `Tape.value`, `Tape.shape`, `Tape.grad` | tensors with `requires_grad` | Operations are recorded on an explicit tape | can't match: a Blood value can't quietly share a graph |
| `Tape.backward`, `Tape.into_param_grads`, `Tape.backward_params` | [`Tensor.backward`](https://docs.pytorch.org/docs/2.6/generated/torch.Tensor.backward.html) | A loss of one element in both. PyTorch adds to earlier gradients; a tape replaces them | can't match: a new tape per step equals calling `zero_grad` |
| `Params`, `Params.new`, `Params.add`, `Params.name`, `Params.value`, `Params.find`, `Params.len`, `Params.count`, `Params.set`, `Params.data_mut` | `Module.named_parameters`, `state_dict` | One explicit list, not attributes found by reflection. Names and order will match | can't match: no reflection over fields |
| `Params.tape`, `Params.training_tape`, `Tape.is_training` | `eval()`, `train()` | The tape carries the mode, not the module | can't match: closest form is the current one |
| `save`, `to_bytes` | [`torch.save`](https://docs.pytorch.org/docs/2.6/generated/torch.save.html) | Writes `.safetensors`, not pickle. PyTorch reads it with the `safetensors` package | can't match: closest form is `.safetensors` |
| `load`, `load_bytes`, `load_old`, `load_old_bytes`, `CheckpointError` | [`torch.load`](https://docs.pytorch.org/docs/2.6/generated/torch.load.html), `load_state_dict` | Missing or extra names fail in both. `.pt` isn't accepted by `load` | gap: `.pt`. done: D20 |
| `LoaderOptions` | [`DataLoader`](https://docs.pytorch.org/docs/2.6/data.html) arguments | `drop_last` agrees; `shuffle` and `batch_size` don't | done: D21 |

Keyword arguments can't be copied in Blood. Options structs with PyTorch's names and defaults take their place, such as `AdamOptions { lr: 0.01f32 }`.

## Not in PyTorch

| Names | What they are | Proposed home |
|---|---|---|
| `torch.models.Attention`, `AttentionMask`, `Encoder`, `Decoder`, `Seq2Seq` | The models that `torch.nn`'s attention and Transformer replaced, with rotary positions, shared key and value heads and caching | `torch.models` (done) |
| `LanguageModel`, `LanguageModel.new`, `LanguageModel.with_head`, `LanguageModel.logits`, `LanguageModel.next_logits`, `LanguageModel.loss`, `LanguageModel.train_step`, `LanguageModel.generate`, `LanguageModel.generate_with`, `LanguageModel.weight_uses`, `LanguageModel.storage_types`, `LanguageModel.store_weights`, `LanguageModel.store_weights_as`, `HeadKind`, `SequenceModel` | A model around any sequence body | `torch.models` (done) |
| `sample`, `most_likely`, `next_input` | Text generation | `torch.models` (done) |
| `Decoder`, `Decoder.new`, `Decoder.decode_cached` | The GPT-style body, and cached decoding | `torch.models` (done) |
| `Transformer.logits`, `Transformer.loss`, `Transformer.train_step`, `Transformer.generate` | Token handling around a Transformer | `torch.models`, as `Seq2Seq` (done) |
| `TransformerConfig`, `TransformerConfig.is_valid`, `NormOrder`, `NormKind`, `Positions`, `Experts` | Settings for those models | `torch.models` (done) |
| `FeedForward`, `FeedForward.new`, `FeedForward.forward`, `MoE`, `MoE.new`, `MoE.forward` | Gated and mixture-of-experts layers | `torch.models` (done) |
| `Cache`, `Cache.new`, `Cache.with_dtype`, `Cache.dtype`, `Cache.memory`, `Cache.len`, `Cache.pending`, `Cache.commit`, `Cache.begin`, `Cache.next_held`, `Cache.keep` | State kept between calls | Stays in `torch`: it uses the tape's private parts |
| `Tape.causal_mask`, `Tape.causal_weights`, `Tape.top_k`, `Tape.rotary`, `Tape.repeat_heads`, `Tape.scatter`, `Tape.add_penalty`, `Tape.with_penalties` | Operations for those models. `top_k` masks values, unlike `torch.topk`, and `scatter` adds rows, like `index_add` | Stay in `torch`, marked as extensions: Blood allows methods only in their type's package |
| `Op`, `Op.inputs`, `MatDims`, `mat_dims`, `last_dim`, `dropout_cut`, `Params.graph`, `Params.blank`, `Params.add_random`, `Params.add_uniform`, `Params.add_full`, `Params.is_blank`, `Params.mark_linear`, `Params.is_linear`, `Tape.next_node`, `Gate`, `Tape.add_gate`, `Tape.gates`, `Tape.reached`, `Tape.is_lazy`, `Tape.param_count`, `Tape.ops`, `Activation.from_name`, `AdamOptions.is_valid`, `AdamOptions.at_step`, `AdamStep`, `vector_norm`, `clip_factor`, `clip_if_asked` | Support for layers and the GPU | Stay |
| `Dtype.block`, `Dtype.block_bytes`, `Dtype.bytes_for`, `Dtype.is_half`, `Dtype.is_quantized`, `Dtype.can_encode`, `Dtype.name`, `Dtype.parse`, `f16_bits`, `from_f16_bits`, `bf16_bits`, `from_bf16_bits`, `encode`, `decode`, `Tensor.stored_shape`, `Tensor.memory`, `Tensor.from_packed`, `Tensor.decode_row` | llama.cpp's storage formats | Stay |
| `USED_BY_MATMUL`, `USED_BY_MATMUL_T`, `USED_BY_LOOKUP`, `USED_OTHERWISE`, `Tape.weight_uses`, `storage_for`, `Params.store_as`, `Params.store_each`, `Params.memory`, `Params.first_stored` | Choosing how weights are stored | Stay |
| `WindowBatch`, `PairBatch` | Batches of tokens | Stay in `torch`, so models don't need `torch.data` |
| `WindowLoader`, `WindowLoader.new`, `WindowLoader.len`, `WindowLoader.next`, `WindowLoader.each_batch`, `Pair`, `SpecialTokens`, `PairLoader`, `PairLoader.new`, `PairLoader.len`, `PairLoader.next`, `PairLoader.each_batch` | Loaders for token sequences | Stay in `torch.data`, already separate |
| `save_as`, `to_bytes_as`, `StoredTensor`, `WeightFiles`, `WeightFiles.open`, `WeightFiles.tensors`, `WeightFiles.contains`, `WeightFiles.read`, `WeightFiles.read_stored`, `read_file_range`, `size_of_file` | Reading and writing weight files | Stay in `torch.io` |
| `Pretrained`, `Pretrained.load`, `Pretrained.load_as`, `Pretrained.load_with`, `Pretrained.load_gguf`, `GgufVocab`, `GgufVocab.load` | Hugging Face and GGUF models. Unrelated to PyTorch's `torch.hub` | Stay in `torch.hub`, which will use `torch.models` |
| `Tokenizer`, `Tokenizer.load`, `Tokenizer.from_json`, `Tokenizer.encode`, `Tokenizer.decode`, `Tokenizer.len`, `TokenizerError` | Text to tokens | Stay in `torch.text` |
| `torch.threads`: `Threaded`, `train_step`, `generate`; in `torch`: `Products`, `Products.Serial`, `Product` and its methods, `PRODUCT_ROWS`, `PRODUCT_COLUMNS`, `PRODUCT_DEPTH`, `Tape.run`, `Tape.backward_params_with` | Matrix products on several CPU threads. PyTorch uses threads without being asked, for more operations | New package, so that `torch` needs no host access |
| `Gpu`, `Gpu.open`, `Gpu.download`, `Gpu.close`, `Gpu.steps`, `Gpu.evaluate`, `Gpu.gradients`, `Gpu.train_step`, `Gpu.generate` | Runs a tape on the GPU. PyTorch moves tensors with `.to("cuda")` instead | Stay in `torch.cuda`; `Gpu.generate` moves to a GPU package next to `torch.models`, or stays and depends on it |
| `Device`, `Device.open`, `Device.close`, `Device.alloc`, `Device.release`, `Device.zero`, `Device.write`, `Device.upload`, `Device.upload_ids`, `Device.read`, `Device.finish`, `Device.launch`, `Buffer`, `Cu`, `CudaError`, `BLOCK`, `MAX_ARGS`, `Kernel`, `NO_TARGET` | The GPU driver layer | Stay in `torch.cuda` |
| `Asm`, `Asm.new`, `Asm.line`, `Asm.fresh`, `Asm.make`, `Asm.finish`, `Asm.int_arg`, `Asm.float_arg`, `Asm.pointer_arg`, `Asm.add`, `Asm.sub`, `Asm.mul`, `Asm.mad`, `Asm.div`, `Asm.rem`, `Asm.test`, `Asm.float`, `Asm.fma`, `Asm.float_test`, `Asm.choose`, `Asm.address`, `Asm.load`, `Asm.load_int`, `Asm.store`, `Asm.accumulate`, `Asm.stop_if`, `Asm.thread`, `Asm.variable`, `Asm.assign`, `Asm.begin_loop`, `Asm.end_loop`, `Asm.block_reduce`, `Asm.exp`, `Asm.ln`, `Asm.negate`, `Asm.logistic`, `Asm.tanh`, `Asm.softplus`, `Asm.normal_cdf`, `Loop` | Writes GPU kernels | Stay in `torch.cuda` |

The `main` functions in the two `examples` packages are programs, not library names.

## What still differs

After every change above, these differ from PyTorch 2.6. None changes a result that both compute, except the last two.

- The [gaps](#gaps) below: files, missing arguments, modules and optimizers.
- What [can't match](#tensors-gradients-data-and-files): one tape per step instead of a graph on each tensor, `f32` arithmetic, options structs instead of keyword arguments, and another random generator, so a seed gives other values.
- `Tape.mask` keeps where `true`. It is a low-level operation; every module named after PyTorch's takes PyTorch's masks.
- `Tape.embedding` takes 1-D ids, and the table comes before them. `Embedding.forward` takes ids of any shape, as a flat list and the shape.
- Threads: PyTorch uses several by default. Here only `torch.threads` does, and only for large matrix products. On one thread, training steps take about as long as PyTorch's; with 4 threads PyTorch needs 0.69 times our time at width 256 and 0.78 times at 512 ([measurements](bench/results.md)).
- PyTorch's shortcut for evaluation without gradients. There a `TransformerEncoder` gives zeros at padded positions, and a lone `TransformerEncoderLayer` gives NaN for a sequence that is all padding. Here both give what they give in training.
- `Tape.softplus` with a `beta` that isn't a power of 2 can differ from PyTorch in the last bit. It multiplies by `beta` and then by `1 / beta`, so above the threshold it gives `(3 * 7.3) * (1 / 3)` where PyTorch gives 7.3.

## Gaps

These are listed, not planned.

### Files

- `.pt` files of `torch.save`: `load` refuses them. Convert them to `.safetensors` in Python.

### Missing arguments

- Everywhere: `device`, `dtype`, `inplace`, `out`.
- `Adam`: `foreach`, `fused`, `capturable`, `differentiable`, and a different setting per parameter group.
- `Embedding`: `max_norm`, `norm_type`, `scale_grad_by_freq`, `sparse`.
- `RNN` and `LSTM`: packed sequences (`torch.nn.utils.rnn`) as input. `LSTM`: `proj_size`. `MultiheadAttention`: `add_bias_kv`, `add_zero_attn`, a float `key_padding_mask`.
- `MultiheadAttention`, the Transformer layers and `Transformer`: `is_causal`, which is only a hint in PyTorch; pass the causal mask instead.
- `Transformer`: `custom_encoder`, `custom_decoder`. `TransformerEncoder`: `enable_nested_tensor`, `mask_check`. `TransformerEncoder` and `TransformerDecoder` take the layers' arguments instead of a layer.
- `cross_entropy`: class probabilities as targets.

### Missing modules and optimizers

**Optimizers (13):** `ASGD`, `Adadelta`, `Adafactor`, `Adagrad`, `AdamW`, `Adamax`, `LBFGS`, `NAdam`, `RAdam`, `RMSprop`, `Rprop`, `SGD`, `SparseAdam`

**Modules (137):** `AdaptiveAvgPool1d`, `AdaptiveAvgPool2d`, `AdaptiveAvgPool3d`, `AdaptiveLogSoftmaxWithLoss`, `AdaptiveMaxPool1d`, `AdaptiveMaxPool2d`, `AdaptiveMaxPool3d`, `AlphaDropout`, `AvgPool1d`, `AvgPool2d`, `AvgPool3d`, `BCELoss`, `BCEWithLogitsLoss`, `BatchNorm1d`, `BatchNorm2d`, `BatchNorm3d`, `Bilinear`, `CELU`, `CTCLoss`, `ChannelShuffle`, `CircularPad1d`, `CircularPad2d`, `CircularPad3d`, `ConstantPad1d`, `ConstantPad2d`, `ConstantPad3d`, `Container`, `Conv1d`, `Conv2d`, `Conv3d`, `ConvTranspose1d`, `ConvTranspose2d`, `ConvTranspose3d`, `CosineEmbeddingLoss`, `CosineSimilarity`, `CrossMapLRN2d`, `DataParallel`, `Dropout1d`, `Dropout2d`, `Dropout3d`, `EmbeddingBag`, `FeatureAlphaDropout`, `Flatten`, `Fold`, `FractionalMaxPool2d`, `FractionalMaxPool3d`, `GLU`, `GRU`, `GRUCell`, `GaussianNLLLoss`, `GroupNorm`, `Hardshrink`, `Hardsigmoid`, `Hardswish`, `Hardtanh`, `HingeEmbeddingLoss`, `HuberLoss`, `InstanceNorm1d`, `InstanceNorm2d`, `InstanceNorm3d`, `KLDivLoss`, `L1Loss`, `LPPool1d`, `LPPool2d`, `LPPool3d`, `LSTMCell`, `LazyBatchNorm1d`, `LazyBatchNorm2d`, `LazyBatchNorm3d`, `LazyConv1d`, `LazyConv2d`, `LazyConv3d`, `LazyConvTranspose1d`, `LazyConvTranspose2d`, `LazyConvTranspose3d`, `LazyInstanceNorm1d`, `LazyInstanceNorm2d`, `LazyInstanceNorm3d`, `LazyLinear`, `LocalResponseNorm`, `LogSigmoid`, `LogSoftmax`, `MSELoss`, `MarginRankingLoss`, `MaxPool1d`, `MaxPool2d`, `MaxPool3d`, `MaxUnpool1d`, `MaxUnpool2d`, `MaxUnpool3d`, `ModuleDict`, `ModuleList`, `MultiLabelMarginLoss`, `MultiLabelSoftMarginLoss`, `MultiMarginLoss`, `NLLLoss`, `NLLLoss2d`, `PReLU`, `PairwiseDistance`, `ParameterDict`, `ParameterList`, `PixelShuffle`, `PixelUnshuffle`, `PoissonNLLLoss`, `RNNBase`, `RNNCell`, `RNNCellBase`, `RReLU`, `ReLU6`, `ReflectionPad1d`, `ReflectionPad2d`, `ReflectionPad3d`, `ReplicationPad1d`, `ReplicationPad2d`, `ReplicationPad3d`, `SELU`, `Sequential`, `SmoothL1Loss`, `SoftMarginLoss`, `Softmax`, `Softmax2d`, `Softmin`, `Softshrink`, `Softsign`, `SyncBatchNorm`, `Tanhshrink`, `Threshold`, `TripletMarginLoss`, `TripletMarginWithDistanceLoss`, `Unflatten`, `Unfold`, `Upsample`, `UpsamplingBilinear2d`, `UpsamplingNearest2d`, `ZeroPad1d`, `ZeroPad2d`, `ZeroPad3d`

`torch.nn.functional` and the rest of `torch` have many more functions without a counterpart here. They aren't listed one by one.
