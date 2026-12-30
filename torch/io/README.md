# torch.io

Saves and loads parameters as `.safetensors`, and reads tensors out of files that other libraries
wrote.

## Checkpoints

```blood
let params = torch.Params.new()
params.add("w", torch.Tensor.full([2], 1.5f32))
torch.io.save(params, "model.safetensors")?

let restored = torch.Params.new()
restored.add("w", torch.Tensor.zeros([2]))
torch.io.load(mut restored, "model.safetensors")?
assert restored.value(0).data == [1.5f32, 1.5f32]
```

Build the same model first, then load into its parameters: names and shapes must match exactly.
If they don't, `load` fails with a `CheckpointError` that says which tensor is wrong, and the
parameters stay as they were. `F32`, `F16` and `BF16` tensors in a file load into parameters of
any of those types, converted as needed.

`save` replaces the file only once the new one is complete. It writes each tensor in its own
type, and quantized ones as the `f32` values they stand for. `save_as(params, path, .BF16)` writes
every tensor in half precision, at half the size. `to_bytes`, `to_bytes_as` and `load_bytes` do
the same without a file. The optimizer's state isn't saved.

Linear weights are `[outputs, inputs]`, as in PyTorch. Older versions of this library had them the
other way round, so saved files now carry a mark. `load` accepts its own mark and that of PyTorch
files (`"format": "pt"`, which Hugging Face's libraries write, but `safetensors.torch.save_file` only
when asked). A file with neither is refused with `CheckpointError.Unmarked` if it holds a square matrix, because nothing
would show that it is the wrong way round. Say so yourself then: `load_with_layout(mut params, path,
.OutputsInputs)` for a file that PyTorch wrote, and `.InputsOutputs` for one from an older version of
this library. A layout that contradicts the file's mark is refused. `load_old` is for files of older
versions only; `save` then writes them as current ones. To mark a file in Python, write it with
`save_file(tensors, path, metadata={"format": "pt"})`.

An `RNN` or `LSTM` from before they had PyTorch's names, two biases and its order of gates is refused by
everything but `load_old`, which converts it: the network then computes what it did. It refuses a
network that the older versions didn't have, such as a bidirectional one.

`load` doesn't read the `.pt` files of `torch.save`: convert them to `.safetensors` in Python.

## Files from other libraries

```blood
let files = torch.io.WeightFiles.open(["model.safetensors"])?
for t in files.tensors() { std.sys.Stdio.eprintln("${t.name}: ${t.dtype} ${t.shape}") }
let w = files.read("w")?
```

`WeightFiles` reads `.safetensors` and the `.pt` or `.bin` archives of `torch.save` (PyTorch 1.6 or
later), one tensor at a time. `F16`, `BF16` and `F64` become `f32`.

A PyTorch file contains a pickle, which in Python can run any code. `pickle.blood` runs nothing: it
knows the few functions that describe tensors and refuses everything else. The file must hold a dict of
tensors, or of such dicts, as `torch.save(model.state_dict(), path)` writes. A whole module, a training
checkpoint with numbers or an optimizer's state in it, or a TorchScript archive is refused, not read in
part. So are damaged files. The archive's checksums are compared too, but for a tensor that uses only
part of a storage there is none, and `torch.save` can be told to leave them out.

`read_file_range(path, at, len)` and `size_of_file(path)` read raw bytes for readers of other
formats, such as `torch.hub`'s GGUF reader; a file shorter than asked fails with
`CheckpointError.Malformed`.

## Files

- `checkpoint.blood`: `save`, `load` and `CheckpointError`
- `weights.blood`: `WeightFiles`, `read_file_range`, and the zip archives inside `.pt` files
- `pickle.blood`: the pickle reader
