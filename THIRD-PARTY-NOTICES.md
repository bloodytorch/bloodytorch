# Third-party notices

[`LICENSE`](LICENSE) covers bloodytorch's own work. The parts below come from other people's work
and stay under their own terms, which `LICENSE` doesn't change.

## llama.cpp

Some of bloodytorch's storage code follows llama.cpp's reference code for its block formats. It
was translated into Blood, so it is a derivative of llama.cpp and stays under llama.cpp's MIT
License, below.

- `torch/dtype.blood`: the block layouts of `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q4_K` and `Q6_K`, and
  the functions `encode_q8_0`, `encode_q4_0`, `decode_q8_0`, `decode_q4_0`, `decode_q4_1`,
  `decode_q5_0`, `scale_min_k4`, `decode_q4_k` and `decode_q6_k`.
- `torch/packed.blood`: quantizing the left side of a product to `Q8_0` blocks for 8-bit dot
  products.

`torch/hub/gguf.blood` reads the `.gguf` file format that llama.cpp defines.

Source: <https://github.com/ggml-org/llama.cpp>, file `LICENSE`, copied from commit
`2bbde6cd123cb9e344cb7fe4f58746c7f28a204d`:

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Cephes Mathematical Library

`exp8` and `tanh8` in `torch/lanes.blood` use the method and polynomials of Cephes' `expf` and
`tanhf`, by Stephen L. Moshier. Cephes is distributed at <https://www.netlib.org/cephes/>, whose
`readme` says:

> Some software in this archive may be from the book _Methods and Programs for Mathematical Functions_ (Prentice-Hall or Simon & Schuster International, 1989) or from the Cephes Mathematical Library, a commercial product. In either event, it is copyrighted by the author. What you see here may be used freely but it comes with no support or guarantee.

## Abramowitz and Stegun

`erfc8` in `torch/lanes.blood` uses formula 7.1.26 of M. Abramowitz and I. A. Stegun (eds.),
*Handbook of Mathematical Functions*, National Bureau of Standards, Applied Mathematics Series 55
(1964). The handbook is a work of the United States government, in the public domain in the
United States.

## PyTorch

bloodytorch contains no PyTorch code. The files named `pytorch_fixtures_tests.blood` hold results
that PyTorch 2.6 computed for `tools/pytorch_fixtures.py`, so that the tests can compare with
PyTorch without needing it. PyTorch is under a BSD-3-Clause license
(<https://github.com/pytorch/pytorch/blob/main/LICENSE>).
