# torch.nn

PyTorch's layers, recurrent networks, attention and Transformer, with its names, arguments and
defaults. A constructor adds the layer's tensors to a `torch.Params` under the name you give;
`forward` records its work on a `torch.Tape`. This library's own models, such as a GPT-style
language model, are in [`torch.models`](../models/README.md).

| | |
|---|---|
| Layers | `Linear`, `Embedding`, `LayerNorm`, `RMSNorm`, `Dropout` |
| Recurrent networks | `RNN`, `LSTM` |
| Attention and Transformer | `MultiheadAttention`, `TransformerEncoderLayer`, `TransformerDecoderLayer`, `TransformerEncoder`, `TransformerDecoder`, `Transformer` |
| For `torch.models` | `SequenceModel`, what a language model's body implements |

## Layers

`Linear` stores its weight as `[outputs, inputs]` and starts uniform within `1 / sqrt(inputs)`, as in
PyTorch. Its `weight` and `bias`, and the `weight` of an `Embedding`, are fields.

The basic layers have PyTorch's arguments and defaults, in its order, after the ones this library
needs:

```blood
let p = torch.Params.new()
let rng = std.rand.seeded(1)
let linear = torch.nn.Linear.new(mut p, "linear", 8, 4, mut rng)              // bias = true
let norm = torch.nn.LayerNorm.new(mut p, "norm", [4])                          // eps = 1e-5, elementwise_affine = true, bias = true
let rms = torch.nn.RMSNorm.new(mut p, "rms", [4])                              // eps = 1.1920929e-7, elementwise_affine = true
let words = torch.nn.Embedding.new(mut p, "words", 100, 8, mut rng, .Some(0))  // padding_idx, else .None
let drop = torch.nn.Dropout.new()                                              // rate = 0.5
let t = p.tape()
let x = words.forward(mut t, [5, 0, 7, 0], .Some([2, 2]))?
let h = linear.forward(mut t, x)?
let n = norm.forward(mut t, h)?
let y = drop.forward(mut t, n)?
assert t.shape(y).to_vec() == [2, 2, 4]
```

PyTorch's `max_norm`, `scale_grad_by_freq` and `sparse` of `Embedding` don't exist here.

## Recurrent networks

`RNN` and `LSTM` are PyTorch's `RNN` and `LSTM`: its parameter names, both biases, order of gates,
starting values and options. A `state_dict` in `.safetensors` loads as it is, if the network has the
name that comes before `weight_ih_l0` in the file.

```blood
let p = torch.Params.new()
let rng = std.rand.seeded(1)
let options = torch.nn.LSTMOptions { batch_first: true, bidirectional: true }  // also bias = true, dropout = 0
let lstm = torch.nn.LSTM.new(mut p, "lstm", 8, 16, 2, mut rng, options)
let t = p.tape()
let x = t.leaf(torch.Tensor.randn([4, 10, 8], 1.0f32, mut rng))
let (y, (h, c)) = lstm.forward(mut t, x)?                                     // starts from zeros
assert t.shape(y).to_vec() == [4, 10, 32] && t.shape(h).to_vec() == [4, 4, 16]
let (_z, _last) = lstm.forward(mut t, x, .Some((h, c)))?                      // or from states
```

- Input is `[time, batch, width]`, or `[batch, time, width]` with `batch_first`, or `[time, width]`
  for one sequence. States are `[layers * directions, batch, hidden]` in every case but the last.
- `RNNOptions` also has `nonlinearity`: `.Tanh` or `.Relu`.
- As the body of a `torch.models.LanguageModel` they read `[batch, time, width]` whatever
  `batch_first` says, and fail if `bidirectional`, which would let them see the token they predict.
- PyTorch's `proj_size` and packed sequences don't exist here.

## Attention and Transformer

`MultiheadAttention` and the Transformer modules are PyTorch's: the same parameter names, starting
values, defaults, masks and results. A `state_dict` saved with `safetensors.torch.save_file` loads
with `torch.io.load_with_layout(mut params, path, .OutputsInputs)`, if the module has the name that
comes before its parameters in the file. PyTorch's keyword arguments of `forward` are fields of
`AttentionOptions` and `SequenceMasks`.

```blood
let p = torch.Params.new()
let rng = std.rand.seeded(1)
let attn = torch.nn.MultiheadAttention.new(mut p, "attn", 16, 4, mut rng)  // dropout = 0, bias = true, batch_first = false
let t = p.tape()
let x = t.leaf(torch.Tensor.randn([10, 2, 16], 1.0f32, mut rng))          // [time, batch, embed_dim]
let causal = torch.nn.Transformer.generate_square_subsequent_mask(10)
let (y, weights) = attn.forward(mut t, x, x, x, torch.nn.AttentionOptions { attn_mask: .Add { values: causal } })?
assert t.shape(y).to_vec() == [10, 2, 16] && weights.is_some()               // averaged over heads: [2, 10, 10]
```

- `true` in `key_padding_mask` (`[batch, keys]`) and in an `AttnMask.Hide` means **ignore**, as in
  PyTorch. `AttnMask.Add` is a float mask. Both kinds of `attn_mask` are `[queries, keys]` or
  `[batch * heads, queries, keys]`.
- A query that no key is left for gets NaN when the weights are asked for, and reads zeros when
  they aren't, which is what the Transformer layers do. PyTorch does the same.
- `kdim` or `vdim` gives `q_proj_weight`, `k_proj_weight` and `v_proj_weight`. Input may be
  unbatched, and the keys may be none.

```blood
let p = torch.Params.new()
let rng = std.rand.seeded(1)
let layer = torch.nn.TransformerLayerOptions { dim_feedforward: 64 }             // ReLU, dropout 0.1, norm_first = false
let options = torch.nn.TransformerOptions { d_model: 16, nhead: 4, num_encoder_layers: 2, num_decoder_layers: 2, layer }
let model = torch.nn.Transformer.new(mut p, "transformer", mut rng, options)    // every matrix Xavier uniform
let t = p.training_tape(0)
let src = t.leaf(torch.Tensor.randn([7, 2, 16], 1.0f32, mut rng))              // [time, batch, d_model]
let tgt = t.leaf(torch.Tensor.randn([5, 2, 16], 1.0f32, mut rng))
let causal = torch.nn.SequenceMasks { mask: .Add { values: torch.nn.Transformer.generate_square_subsequent_mask(5) } }
let padding = torch.nn.SequenceMasks { key_padding_mask: [false, false, false, false, false, true, true, false, false, false, false, false, false, false] }
let y = model.forward(mut t, src, tgt, padding, causal, padding)?             // source, target and memory masks
assert t.shape(y).to_vec() == [5, 2, 16]
```

- `Transformer` has PyTorch's final norms, `encoder.norm` and `decoder.norm`, and takes and gives
  vectors: embeddings, positions and an output layer are yours to add. `torch.models.Seq2Seq` has
  them.
- `TransformerEncoder.new` and `TransformerDecoder.new` take the layers' own arguments, where PyTorch
  takes a layer, and `norm: true` for the final norm, where PyTorch takes a module. As in PyTorch,
  every layer starts as a copy of the first.
- The activation is any `torch.Activation`. PyTorch's `is_causal` hints, `custom_encoder`,
  `custom_decoder`, `enable_nested_tensor`, `add_bias_kv`, `add_zero_attn` and float
  `key_padding_mask` don't exist here. Neither does PyTorch's shortcut for evaluation without
  gradients, where a `TransformerEncoder` gives zeros at padded positions and a lone encoder layer
  gives NaN for a sequence that is all padding. Here both give what they give in training.

## Files

`layers.blood` has the basic layers and the `SequenceModel` trait. `recurrent.blood` has what `RNN`
and `LSTM` share. `attention.blood` has `MultiheadAttention`, and `transformer.blood` everything built
from it. `rnn.blood` and `lstm.blood` have the networks they are named after.
