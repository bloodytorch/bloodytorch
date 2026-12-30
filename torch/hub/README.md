# torch.hub

Builds a language model with trained weights from a Hugging Face model folder or a llama.cpp
`.gguf` file. It doesn't download anything.

```blood
let m = torch.hub.Pretrained.load("gpt2")?
let rng = std.rand.seeded(0)
let ids: Vec<u64> = [464, 3290]
m.model.generate(m.params, mut ids, 40, m.config.context, 0.0f32, mut rng)?
```

The folder needs `config.json` and the weights: `model.safetensors` or `pytorch_model.bin`, whole or
split into parts with an `.index.json`. For text instead of token numbers, load its
`tokenizer.json` with `torch.text`.

`Pretrained.load_as(folder, .Q8_0)` stores the weights of matrix products as another type (see
`torch.models`' README), converting each tensor as it is read, so the model never has to fit in
memory as `f32`. `load_with` also stores the output layer in that type.

It supports `model_type` `gpt2` and `llama`. Settings that would change the results, such as
`rope_scaling`, are refused with `torch.io.CheckpointError.Unsupported` instead of ignored.

## llama.cpp files

```blood
let m = torch.hub.Pretrained.load_gguf("SmolLM2-360M-Instruct-Q4_K_M.gguf")?
let vocab = torch.hub.GgufVocab.load("SmolLM2-360M-Instruct-Q4_K_M.gguf")?
```

`load_gguf` reads a `.gguf` file of the `llama` architecture: Llama, SmolLM, Mistral and others
that share it. The weights keep the file's own types: `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`,
`Q4_1`, `Q5_0`, `Q4_K` and `Q6_K`, so a `Q4_K_M` file stays as small in memory as on disk. Such a
model can generate but not train: `Tape.backward` fails with `torch.ShapeError.Stored`.

llama.cpp's converter reorders the rows of the query and key weights for its own way of rotating
positions; `load_gguf` puts them back. Other tensor types, other architectures, rope scaling and
rotary positions on part of each head are refused with `CheckpointError.Unsupported`. A file that
is truncated or has a bad header fails with `CheckpointError.Malformed`; the header is checked by
Blood's `gguf` package before anything else is read.

`GgufVocab.load` returns the tokenizer that the file carries: its kind (`gpt2` or `llama`), the
token texts, the merges and the begin and end tokens.

`Pretrained` has public `params`, `model` and `config`, so you can also train it further, save it
with `torch.io.save`, or run it with `torch.cuda`.
