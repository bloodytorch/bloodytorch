# torch.cuda.examples

Programs that need an NVIDIA GPU. Run them from the root of the repository.

| Program | What it does |
|---|---|
| `bench` | times training steps of three model sizes on the CPU and the GPU |
| `generate` | continues a text with a GPT-2 or Llama model from a Hugging Face folder |

```sh
blood run --release torch.cuda.examples.bench.main
blood run --release torch.cuda.examples.generate.main -- ~/models/gpt2 "The dog" 40
```
