# torch.examples

Programs that use the library on the CPU. Run them from the root of the repository; `--release`
takes longer to build and runs faster.

| Program | What it does |
|---|---|
| `char_lm` | trains a character-level RNN, LSTM or Transformer, and saves or loads it |
| `reverse` | trains an encoder-decoder Transformer to reverse strings |
| `generate` | continues a text with a GPT-2 or Llama model from a Hugging Face folder |
| `quality` | measures memory, speed and perplexity of a model whose weights are stored as another type |
| `bench_threads` | times matrix products and training steps on one thread and on several |
| `bench` | times matrix products, single operations, training steps and a very small model; `bench/pytorch_bench.py` times the same in PyTorch |

```sh
blood run torch.examples.char_lm.main -- transformer --activation silu --save model.safetensors
blood run torch.examples.char_lm.main -- transformer --activation silu --load model.safetensors --steps 0
blood run torch.examples.reverse.main
blood run --release torch.examples.generate.main -- ~/models/gpt2 "The dog" --tokens 40
blood run --release torch.examples.quality.main -- ~/models/gpt2 book.txt --dtype q4_0
blood run --release torch.examples.quality.main -- model-Q4_K_M.gguf book.txt --tokenizer tokenizer.json
blood run --release torch.examples.bench.main -- matmul    # or shapes, ops, train, mini, or nothing for all
```

`quality` reports perplexity on the start of the text (lower is better; compare only runs of the
same model on the same text). `--dtype` converts the weights after loading; 4-bit types keep the
output layer at `Q8_0` unless `--pure` is given.
