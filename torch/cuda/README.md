# torch.cuda

Runs `torch` models on an NVIDIA GPU. It calls the library that comes with the driver (`libcuda`),
so you don't need the CUDA toolkit. It is set up for Linux, including WSL 2.

Because it calls C code, a package that uses it must allow that:

```blood
Dep { name: "torch.cuda", source: .., allow_ffi: true }
```

## Training and generating

Provide `torch.cuda.Cu`, copy the parameters to the GPU with `Gpu.open`, and give it lazy tapes from
`params.graph`:

```blood
let rng = std.rand.seeded(1)
let params = torch.Params.new()
let config = torch.models.TransformerConfig { width: 16, heads: 2, layers: 1, context: 8 }
let body = torch.models.Decoder.new(mut params, "decoder", config, mut rng)
let model = torch.models.LanguageModel.new<torch.models.Decoder>(mut params, 5, 16, move body, mut rng)
provide { torch.cuda.Cu } {
    let gpu = torch.cuda.Gpu.open(params)?
    for step in 0..10 {
        let t = params.graph(.Some(step))
        let loss = model.loss(mut t, [0, 1, 2, 3], [1, 2, 3, 4], 1)?
        gpu.train_step(t, loss, torch.optim.AdamOptions { lr: 0.01f32 }, .Some(1.0f32))?
    }
    let ids: Vec<u64> = [0]
    gpu.generate(model, params, mut ids, 4, config.context, 0.0f32, mut rng)?
    // The trained values stay on the GPU until you ask for them.
    gpu.download(mut params)?
    gpu.close()
}
```

`train_step` applies Adam exactly as `torch.optim` does, and clips gradients only if given a limit. `gradients` and
`evaluate` run a tape without changing any parameter. Results agree with the CPU up to rounding.
A mixture of experts with dropout is the exception: the CPU runs each expert on fewer rows, so it
drops other elements.

## Files

- `driver.blood`: the driver's functions (`Cu`) and `Device`, which owns GPU memory
- `gpu.blood`: `Gpu`, and how each `torch.Op` runs forwards and backwards
- `kernels.blood`: the GPU programs, written with the PTX assembler in `asm.blood`

The tests compare every operation with the CPU, so they need a GPU.
