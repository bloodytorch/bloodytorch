# torch.threads

Training and generation on several CPU threads, in pure Blood.

- `train_step` and `generate` do what `LanguageModel.train_step` and `generate` do.
- `Threaded` is the layer behind them. It shares out large matrix products, and leaves small ones and every other
  operation on one thread.

Your program provides the threads:

```blood
let rng = std.rand.seeded(1)
let params = torch.Params.new()
let config = torch.models.TransformerConfig { width: 32, heads: 2, layers: 1, context: 8 }
let body = torch.models.Decoder.new(mut params, "decoder", config, mut rng)
let model = torch.models.LanguageModel.new<torch.models.Decoder>(mut params, 10, 32, move body, mut rng)
let opt = torch.optim.Adam.new(params, torch.optim.AdamOptions { lr: 0.001f32 })
provide { std.tasks.PoolTasks } {
    let loss = torch.threads.train_step(model, mut params, mut opt, [1, 2, 3, 4], [2, 3, 4, 5], 1, .Some(1.0f32))?
    assert loss > 0.0f32
}
```

`BLOOD_THREADS=6` sets how many threads there are; otherwise it is the number of CPUs. Each
thread gets at least 16 million multiplications, so products below 32 million, and with them small models, run on one
thread without a setting. Try the number of fast cores too: hyperthreads and slow cores add little. `torch.examples.bench_threads.main` times both ways on
your machine.

## Same results

A model gives the same bits with any number of threads, and the same as without this package, unless it has
experts.

With `experts`, results agree up to rounding, but this can be slower than one thread. These functions record the whole
model before computing it, so every expert runs on every token instead of only the chosen ones.

## Other models

Record a lazy tape, compute it with `Tape.run`, and get the gradients with `Tape.backward_params_with`:

```blood
let params = torch.Params.new()
let w = params.add("w", torch.Tensor.from_vec([2, 1], [0.5f32, -1.0f32])?)
let t = params.graph(.None)
let x = t.leaf(torch.Tensor.from_vec([1, 2], [3.0f32, 4.0f32])?)
let loss = t.sum(t.matmul(x, w)?)
provide { std.tasks.PoolTasks, torch.threads.Threaded } {
    t.run()
    assert t.value(loss).data == [-2.5f32]
    assert torch.Tape.backward_params_with(move t, loss)? == [[3.0f32, 4.0f32]]
}
```

`products.blood` has the layer and `train.blood` the two functions.
