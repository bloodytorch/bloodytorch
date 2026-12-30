# torch.models

This library's own models, which PyTorch doesn't have. They are built from the layers of
[`torch.nn`](../nn/README.md), and add their tensors to a `torch.Params` under the name you give.

| | |
|---|---|
| Language models | `LanguageModel` around any `torch.nn.SequenceModel`: `Decoder`, `torch.nn.RNN`, `torch.nn.LSTM` |
| Encoder-decoder | `Seq2Seq`, an `Encoder` and a `Decoder` with their embeddings, output layer and padding |
| Parts | `TransformerConfig`, `Attention` (rotary positions, shared key and value heads, a cache), `FeedForward`, `MoE` |

## A language model

```blood
let rng = std.rand.seeded(1)
let params = torch.Params.new()
let config = torch.models.TransformerConfig { width: 16, heads: 2, layers: 1, context: 8 }
let body = torch.models.Decoder.new(mut params, "decoder", config, mut rng)
let model = torch.models.LanguageModel.new<torch.models.Decoder>(mut params, 5, 16, move body, mut rng)
let opt = torch.optim.Adam.new(params, torch.optim.AdamOptions { lr: 0.02f32 })
// One sequence of four tokens, and the token that follows each.
let loss = model.train_step(mut params, mut opt, [0, 1, 2, 3], [1, 2, 3, 4], 1, .Some(1.0f32))?
assert loss > 0.0f32
let ids: Vec<u64> = [0]
model.generate(params, mut ids, 4, config.context, 0.0f32, mut rng)?
assert ids.len() == 5
```

Swap `Decoder` for `torch.nn.RNN` or `torch.nn.LSTM` and the rest stays the same. A batch is several equally long
sequences laid end to end, with their number as the last argument.

The linear layers inside `LanguageModel`, `Decoder` and `Seq2Seq` start normal, with zero biases,
rather than PyTorch's uniform values. Their defaults are GPT-2's: GELU, normalization first, no
dropout and an inner width of `4 * width`. For PyTorch's own Transformer, with its names and
defaults, see `torch.nn.Transformer`.

## Transformer settings

`TransformerConfig` defaults to a GPT-2 style block. A Llama style one is:

```blood
let llama = torch.models.TransformerConfig {
    width: 64, heads: 4, layers: 2, context: 128
    positions: .Rotary(10000.0f32), kv_heads: .Some(2), norm_kind: .Rms
    gated: true, bias: false, activation: .Silu
}
assert llama.is_valid()
```

`experts: .Some(torch.models.Experts { count: 4, top_k: 2 })` replaces each feed-forward network with a
mixture of experts. Constructors trap if `is_valid()` is false, so call it first on settings that
come from a user or a file.
## Smaller weights for generating

`model.store_weights(mut params, .Q8_0)?` stores the weights of the model's matrix products as
`F16`, `BF16`, `Q8_0` or `Q4_0`; norms and biases stay `f32`. A 4-bit type keeps the output layer
at `Q8_0`, as llama.cpp does; `storage_types` and `store_weights_as` choose per parameter.
`generate_with` takes your own cache, such as `torch.Cache.with_dtype(.BF16)`. Training stored
weights fails with `torch.ShapeError.Stored`.

## Your own sequence model

Implement `SequenceModel.run`, which maps `[batch, time, width]` to the same shape and keeps its
state in the `torch.Cache`. An output may depend only on inputs up to its own time. `LanguageModel`
then gives you training and cached generation. Implement `run_last` too if your model can compute the
last output alone with less work; generation uses it. `run_sequence` in `torch/nn/recurrent.blood` is the
shortest example.

## Files

`config.blood` has `TransformerConfig` and what the blocks share. `layers.blood` has how this
package starts a linear layer. Every other file is named after the model or layer in it.
