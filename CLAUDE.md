# bloodytorch

A PyTorch-style library in Blood, a pre-alpha language that changes between releases. Don't write it
from memory: load the `blood` skill first, and check names with `blood show` and `blood map`.

The skill is Blood's own, for the version pinned in `workspace.blood`. It isn't in Git. If
`.claude/skills/blood` is missing or the pin has changed, copy it again:

```sh
rm -rf .claude/skills/blood && mkdir -p .claude/skills
cp -r ~/.blood/toolchains/v0.0.25/share/skill .claude/skills/blood
```

`blood guide style`, `naming`, `packages`, `testing` and `ffi` cover the rest, offline.

## Commands

```sh
blood test torch/nn                    # inner loop: the package you changed
blood test -k 'part of a test title'
blood check && blood lint              # finish gate, once at the end
blood test                             # all packages; torch.cuda needs an NVIDIA GPU
python3 tools/snippets/check.py --site ../bloodytorch.github.io  # the examples in the docs and on the site
```

## Layout

One package per folder under `torch/`; folder, package name and `namespace` match (`torch/nn` is
`torch.nn`). A new package also goes in `workspace.blood` and in the table in `README.md`.

- Dependencies only point this way: `torch` <- `torch.optim` <- `torch.nn` <- `torch.models` <- `torch.hub`,
  `torch.cuda`.
  `torch.data` and `torch.io` need only `torch`; `torch.text` needs nothing.
- Every manifest sets `caps`. `torch`, `torch.optim`, `torch.nn` and `torch.models` stay at `caps: []`. Anything
  more than another package's `caps` has to be granted by every user of the library.
- Programs (`main`) go in the two `examples` packages only. A library package with a `main` can be
  refused when another repository fetches it.
- Refer to other packages by full name (`torch.Tape`, `torch.nn.Linear`); there are no imports.

## Conventions

- Mark everything `pub` or `priv`. `priv` fields and functions can't be used from another `torch.*`
  package; add a small documented `pub` function to the owning package instead.
- A method can only be declared in its type's package. Elsewhere, write a function:
  `torch.io.save(params, path)`.
- `///` says what the signature doesn't: shapes, units, ordering, ownership, when it fails.
- Shape problems fail with `ShapeError`; bad files fail with a typed error and never trap.
- Tests go in a sibling `*_tests.blood`, with sentences as titles. A new operation needs a check of
  its gradient against central differences.
- When public names or behavior change, update that package's `README.md` in the same change.

## Changes that touch several files

- **New `Op`:** the `Op` case and its `Tape` method (`torch/autograd.blood`), `compute` and
  `backward_node` (`torch/execute.blood`), then `forward_node` and `backward_node`
  (`torch/cuda/gpu.blood`), with tests in `torch` and `torch.cuda`.
- **New `Activation`:** the places listed at the top of `torch/activation.blood`, then
  `activation_number` and its program in `torch/cuda/kernels.blood`.
- **Parameter names** are the checkpoint format. Renaming one breaks saved files and the mapping in
  `torch/hub/pretrained.blood`.
- **`torch.nn` is PyTorch's:** its names, arguments and defaults. Models that PyTorch doesn't have go
  in `torch.models`.
