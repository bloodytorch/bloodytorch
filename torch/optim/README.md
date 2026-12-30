# torch.optim

The Adam optimizer and gradient clipping, with the formulas, options and defaults of PyTorch 2.6.

```blood
let params = torch.Params.new()
let w = params.add("w", torch.Tensor.full([2], 1.0f32))
// Create the optimizer after every parameter has been added.
let opt = torch.optim.Adam.new(params, torch.optim.AdamOptions { lr: 0.1f32 })
for _step in 0..100 {
    let t = params.tape()
    let squares = t.mul(w, w)?
    let loss = t.sum(squares)
    t.backward(loss)?
    let grads = torch.Tape.into_param_grads(move t)
    // Optional: at most a joint norm of 1.
    torch.optim.clip_grad_norm_(mut grads, 1.0f32, torch.optim.ClipOptions {})?
    opt.step(mut params, grads)
}
assert params.value(0).data[0].abs() < 0.1f32
```

- `Adam.step` never clips. `clip_grad_norm_` does, with PyTorch's formula and options: it returns
  the norm from before, and a NaN norm makes every gradient NaN unless `error_if_nonfinite` is set,
  when it fails with `NonFiniteNorm`.
- A parameter that the loss didn't depend on has an empty gradient, as `None` in PyTorch. `step`
  leaves it alone, and counts steps for each parameter.
- `AdamOptions` has PyTorch's `lr` (0.001), `betas`, `eps`, `weight_decay`, `amsgrad` and `maximize`.
  `Adam.new` refuses what PyTorch refuses, such as a negative `lr` or a model without parameters.
- `opt.options.lr` can be changed between steps, for a learning-rate schedule.
- Not here: `foreach`, `fused`, `capturable` and `differentiable`, which don't change the results, and
  different settings per parameter group.
- `AdamOptions.at_step` is public so that `torch.cuda` computes the same updates on the GPU.

The models in `torch.models` have a `train_step` that does all of this for one batch, and clips only if
given a limit.

## Files

- `adam.blood`: `Adam`
- `clip.blood`: `clip_grad_norm_` and what `torch.cuda` shares with it
