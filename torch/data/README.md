# torch.data

Batches of token sequences, in order or shuffled by a seed.

- `WindowLoader` cuts one long token sequence into windows for a `LanguageModel`.
- `PairLoader` pads source and target pairs for a `Transformer`.

```blood
let options = torch.data.LoaderOptions { batch_size: 2, shuffle: true, seed: 7 }
let loader = torch.data.WindowLoader.new([i for i in 0..100], 8, 8, options)
let windows: u64 = 0
while loader.next() is .Some(b) {
    // b.ids and b.targets each hold b.batch windows of 8 tokens, laid end to end.
    windows += b.batch
}
assert windows == loader.len()
```

`next` returns `.None` at the end of an epoch; the call after that starts another. With `shuffle` it has
a new order, and the same seed always gives the same batches. As in PyTorch, `shuffle` is off and
`batch_size` is 1 unless you say otherwise, so ask for shuffling when you train.

## Preparing batches on other threads

`each_batch(workers)` calls your code with the batches left in the epoch while `workers` tasks
build later ones. The order is the same as with `next`, whatever the timing; for training, set
`shuffle: true` here too. If the scope it runs in is cancelled, it fails with `std.tasks.Cancelled`
rather than end the epoch early. It needs `std.tasks.Tasks`, which your program provides:

```blood
let loader = torch.data.WindowLoader.new([i for i in 0..100], 8, 1, torch.data.LoaderOptions { batch_size: 4 })
let seen: u64 = 0
provide { std.tasks.PoolTasks } {
    loader.each_batch(2) { move b =>
        seen += b.batch
        .Ok(())
    }?
}
assert seen == loader.len()
```

The batches themselves, `torch.WindowBatch` and `torch.PairBatch`, are in `torch`, so that models
don't depend on this package.
