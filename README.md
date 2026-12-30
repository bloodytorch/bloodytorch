# bloodytorch

A small PyTorch-style library in pure [Blood](https://github.com/anomalyco/blood): tensors,
automatic differentiation, RNNs, LSTMs and Transformers, data loaders, checkpoints, and loading of
GPT-2 and Llama models. It runs on the CPU, and optionally on an NVIDIA GPU.

**This is an experimental project, not for production.** It needs Blood, a pre-alpha language
that changes between releases. It is tested with Blood 0.0.25, which the workspace pins, and 0.0.26;
other versions may not compile it. bloodytorch is not affiliated with or endorsed by PyTorch, the
PyTorch Foundation or Meta. It follows PyTorch's documented names and behavior, and contains none
of PyTorch's code.

## Packages

Each package is a folder with its own `package.blood` and README. Take only the ones you need.

| Package | What it has | Host access |
|---|---|---|
| [`torch`](torch/README.md) | `Tensor`, `Tape` (autograd), `Params`, `Activation`, `Cache` | none |
| [`torch.optim`](torch/optim/README.md) | `Adam`, gradient clipping | none |
| [`torch.nn`](torch/nn/README.md) | PyTorch's layers, `RNN`, `LSTM`, `MultiheadAttention`, `Transformer` | none |
| [`torch.models`](torch/models/README.md) | this library's own models: GPT-style `Decoder`, `LanguageModel`, `Seq2Seq` | none |
| [`torch.data`](torch/data/README.md) | batches, shuffled if asked, optionally prepared by other threads | `.Scheduler` |
| [`torch.io`](torch/io/README.md) | `.safetensors` checkpoints, reading PyTorch files | `.Fs` |
| [`torch.text`](torch/text/README.md) | the GPT-2 style tokenizer | `.Fs` |
| [`torch.hub`](torch/hub/README.md) | GPT-2 and Llama models from Hugging Face folders and llama.cpp `.gguf` files | `.Fs` |
| [`torch.threads`](torch/threads/README.md) | training and generation on several CPU threads | `.Scheduler` |
| [`torch.cuda`](torch/cuda/README.md) | training and generation on an NVIDIA GPU | C code (`allow_ffi`) |

[`torch.examples`](torch/examples/README.md) and
[`torch.cuda.examples`](torch/cuda/examples/README.md) are programs, not libraries.

```text
torch <- torch.optim <- torch.nn <- torch.models <- torch.hub -> torch.io -> torch
torch <- torch.data                                 torch.cuda -> torch.models
                                                    torch.threads -> torch.models
torch.text (depends on nothing)
```

## Speed

Training steps of small GPT-style models on one laptop (Intel i5-13420H), 5 rounds. The figures are PyTorch 2.6's time
divided by bloodytorch's, so above 1 bloodytorch is faster:

| Width | 1 thread | 4 threads |
|---:|---|---|
| 64 | 1.03, level | 0.86, inconclusive |
| 256 | 0.98, level | 0.69, PyTorch is faster |
| 512 | 0.97, level | 0.78, PyTorch is faster |

4 threads need [`torch.threads`](torch/threads/README.md), and small models gain nothing from them. Every round, the
method and the known limits are in [`bench/results.md`](bench/results.md).

## Use it in your project

Add packages from the main branch of this repository. `--path` picks the folder, and every package
except `torch` itself also needs `--name`.

```sh
blood new app && cd app
REPO=github:bloodytorch/bloodytorch
blood pkg add $REPO --branch main --path torch
blood pkg add $REPO --branch main --path torch/optim --name torch.optim
blood pkg add $REPO --branch main --path torch/nn    --name torch.nn
blood pkg add $REPO --branch main --path torch/models --name torch.models
blood pkg add $REPO --branch main --path torch/data  --name torch.data --caps Scheduler
blood pkg add $REPO --branch main --path torch/io    --name torch.io   --caps Fs
blood pkg add $REPO --branch main --path torch/text  --name torch.text --caps Fs
blood pkg add $REPO --branch main --path torch/hub   --name torch.hub  --caps Fs
blood pkg add $REPO --branch main --path torch/threads --name torch.threads --caps Scheduler
blood pkg add $REPO --branch main --path torch/cuda  --name torch.cuda --allow-ffi
blood pkg lock
```

If your `package.blood` sets `caps`, it must include what you grant here. Packages that these
depend on are fetched for you, but add each one that your own code names.

Then train a model, save it, and generate from it:

```blood
/// Learns one short sequence of tokens, then writes it out.
namespace app

pub fn main() needs { std.sys.Fs, std.sys.Stdio } fails { std.sys.IoError, torch.ShapeError } {
    let rng = std.rand.seeded(1)
    let params = torch.Params.new()
    let config = torch.models.TransformerConfig { width: 16, heads: 2, layers: 1, context: 8 }
    let body = torch.models.Decoder.new(mut params, "decoder", config, mut rng)
    let model = torch.models.LanguageModel.new<torch.models.Decoder>(mut params, 5, config.width, move body, mut rng)
    let opt = torch.optim.Adam.new(params, torch.optim.AdamOptions { lr: 0.02f32 })
    let ids: Vec<u64> = [0, 1, 2, 4, 1, 3, 0, 1]
    let next: Vec<u64> = [1, 2, 4, 1, 3, 0, 1, 2]
    for _step in 0..80 { model.train_step(mut params, mut opt, ids, next, 1, .Some(1.0f32))? }
    torch.io.save(params, "model.safetensors")?
    let out: Vec<u64> = [0]
    model.generate(params, mut out, 7, config.context, 0.0f32, mut rng)?
    std.sys.Stdio.write_out("$out\n")?
}
```

`blood map 'torch.nn.*' --docs` lists everything a package offers, with its documentation.

## Coming from PyTorch

| PyTorch | Here |
|---|---|
| `model.parameters()` | one `torch.Params` that every layer adds its tensors to |
| the graph built behind each tensor | an explicit `torch.Tape`, made by `params.tape()` |
| `model.train()` / `model.eval()` | `params.training_tape(seed)` / `params.tape()` |
| `loss.backward()`, `optimizer.step()` | `tape.backward(loss)`, `opt.step(mut params, grads)` |
| `torch.save(model.state_dict(), f)` | `torch.io.save(params, f)` |
| linear weights of `[outputs, inputs]` | the same |

[`MIGRATING.md`](MIGRATING.md) lists what changed on the way to PyTorch 2.6's names and behavior, and how
to convert older saved files.

## Work on the library

```sh
blood test torch/nn              # one package
blood test                       # everything; torch.cuda needs an NVIDIA GPU
blood check && blood lint        # before committing
blood run torch.examples.char_lm.main -- transformer --steps 100
```

The workspace pins Blood 0.0.25, and `package.lock` locks Blood's own packages to that release. To
work with 0.0.26, run `BLOOD_TOOLCHAIN=0.0.26 blood pkg update` first, and don't commit the lock file
it changes.

[`CLAUDE.md`](CLAUDE.md) has the conventions, for people and for coding agents.

## License

[MITNC-1.0](LICENSE) ("MIT + NO CLAUDE"): MIT-style rights for everyone except Anthropic and its
affiliates. It is source-available, not an OSI-approved open source license. It covers everything
except what [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md) lists, which keeps its own terms: code
that follows llama.cpp (MIT), and the methods of Cephes and of Abramowitz and Stegun.
