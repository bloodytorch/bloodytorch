# CPU speed: bloodytorch and PyTorch

Measured with `torch/examples/bench.blood` and `bench/pytorch_bench.py`, which time the same
products and the same model. Each figure is a median. Matrix products run at least 10 times, and
as many more as fit in one second; training steps run 10 times. Two warm-up runs come first and
aren't counted. GFLOPS is `2 m n k batch / time`.

## Before, after and PyTorch, 30 December 2026

Everything from [a backward pass that frees its buffers](#a-backward-pass-that-frees-its-buffers) on, together, on
the laptop described under [Machine and builds](#machine-and-builds) with nothing else running.

- "Before" is the version that the next section measures; "after" is this one. PyTorch is 2.6.0+cu124, without
  `torch.compile`. Blood 0.0.25, `--release`.
- Whole training steps, as in the next section. With one thread, all are pinned to CPU 4. With 4 threads, "after"
  is `torch.threads.train_step`, and it and PyTorch are pinned to CPUs 0, 2, 4 and 6. "Before" can't use
  threads, so its one-thread time stands in both comparisons.
- 5 rounds, with the programs in random order in each. A round's figure is the median of its 10 steps, and its ratio
  is the other program's time divided by "after": above 1, "after" is faster.
- A verdict of "faster" needs a lead in every round and a median ratio of at least 1.10. "Level" is a median
  ratio under 1.10 either way. Anything else is "inconclusive".

| Model | Threads | Against | Round 1 | 2 | 3 | 4 | 5 | Median | Verdict |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| width 64, 2 layers | 1 | before | 1.15 | 1.16 | 1.81 | 1.05 | 1.16 | 1.16 | faster than before |
| width 64, 2 layers | 1 | PyTorch | 0.99 | 1.08 | 1.00 | 1.03 | 1.10 | 1.03 | level |
| width 64, 2 layers | 4 | before | 1.11 | 0.78 | 1.84 | 1.15 | 1.06 | 1.11 | inconclusive |
| width 64, 2 layers | 4 | PyTorch | 0.88 | 0.64 | 1.77 | 0.86 | 0.80 | 0.86 | inconclusive |
| width 256, 4 layers | 1 | before | 1.81 | 1.52 | 1.55 | 1.65 | 1.52 | 1.55 | faster than before |
| width 256, 4 layers | 1 | PyTorch | 1.04 | 0.95 | 1.06 | 0.98 | 0.94 | 0.98 | level |
| width 256, 4 layers | 4 | before | 3.20 | 2.77 | 1.54 | 2.91 | 2.96 | 2.91 | faster than before |
| width 256, 4 layers | 4 | PyTorch | 0.69 | 0.74 | 0.45 | 0.89 | 0.69 | 0.69 | PyTorch faster |
| width 512, 6 layers | 1 | before | 1.45 | 1.43 | 1.47 | 1.45 | 1.51 | 1.45 | faster than before |
| width 512, 6 layers | 1 | PyTorch | 1.05 | 0.96 | 1.05 | 0.97 | 0.97 | 0.97 | level |
| width 512, 6 layers | 4 | before | 3.03 | 3.23 | 3.14 | 3.13 | 3.39 | 3.14 | faster than before |
| width 512, 6 layers | 4 | PyTorch | 0.71 | 0.88 | 0.76 | 0.78 | 0.81 | 0.78 | PyTorch faster |

Milliseconds per step, as the fastest step of all rounds and the median of the rounds' medians:

| Model | Before, 1 thread | After, 1 | PyTorch, 1 | After, 4 threads | PyTorch, 4 |
|---|---:|---:|---:|---:|---:|
| width 64, 2 layers | 18.2 / 20.1 | 15.6 / 17.2 | 16.6 / 18.4 | 14.7 / 17.8 | 12.6 / 15.6 |
| width 256, 4 layers | 284 / 326 | 185 / 198 | 183 / 205 | 103 / 112 | 65 / 83 |
| width 512, 6 layers | 1,285 / 1,454 | 944 / 991 | 887 / 975 | 421 / 461 | 292 / 359 |

4 threads against 1, both "after", in each round: 0.96, 0.67, 1.02, 1.10 and 0.92 at width 64 (level); 1.77, 1.82,
1.00, 1.76 and 1.95 at width 256 (median 1.77, but inconclusive because of round 3); 2.08, 2.26, 2.14, 2.15 and 2.24
at width 512 (faster, median 2.15).

**Known limits**

- With 4 threads, PyTorch needs 0.69 times our time at width 256 and 0.78 times at 512. Only large matrix
  products are shared here.
- Without `BLOOD_THREADS` there are 12 threads on this laptop, not pinned. One thread's time divided by theirs was
  1.00 at width 32, 1.03 at 64 and 1.18 at 256 (medians of 5 rounds). At width 128 it was 0.97, 0.80, 0.88, 0.95 and
  0.90, so slower in every round. In 8 more rounds it was 0.93 to 1.11, with a median of 1.03. All 13 have a
  median of 0.97, so level, but some runs of a mid-sized model can be slower. `BLOOD_THREADS=4` gave 1.18 there.

## Training steps, 30 December 2026

These are from before [a backward pass that frees its buffers](#a-backward-pass-that-frees-its-buffers),
which made a step 11 to 41% faster. The sections after "Machine and builds" are older, and each describes the
version it names.

- bloodytorch 0.1.0, the version of 30 December 2026, built with Blood 0.0.25 and `--release`. Only
  `torch.data`, tests and docs have changed since, and the benchmark doesn't use `torch.data`.
- PyTorch 2.6.0+cu124, plain (no `torch.compile`).
- One laptop: a 13th Gen Intel Core i5-13420H, under WSL2 on Windows. One thread for both, pinned to CPU 4.
- Whole training steps of the small GPT-style models described under [Training steps](#training-steps):
  forward, backward, clipping and Adam. Each round times 10 steps after 2 uncounted ones.
- 5 rounds. In each, bloodytorch ran, then an earlier build of the same day (not listed), then PyTorch.

Milliseconds per step. The minimum is the fastest step of all rounds, and the median is the median of
the rounds' medians. "Slower" is bloodytorch's time divided by PyTorch's. "Varied" is how far the
rounds' minimums lie apart.

| Model | bloodytorch min | PyTorch min | Slower | bloodytorch median | PyTorch median | Slower | bloodytorch varied | PyTorch varied |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| width 64, 2 layers | 17.3 | 15.7 | 1.10 | 19.7 | 19.9 | 0.99 | 9% | 23% |
| width 256, 4 layers | 290 | 169 | 1.72 | 329 | 185 | 1.78 | 8% | 11% |
| width 512, 6 layers | 1,221 | 822 | 1.49 | 1,408 | 897 | 1.57 | 15% | 7% |

Every round, in milliseconds. "Spread" is the 10th-to-90th percentile range as a share of the median.

| Model | Round | bloodytorch min | median | spread | PyTorch min | median | spread |
|---|---:|---:|---:|---:|---:|---:|---:|
| width 64, 2 layers | 1 | 17.5 | 20.7 | 78% | 17.9 | 21.3 | 54% |
| width 64, 2 layers | 2 | 17.6 | 19.3 | 42% | 19.4 | 20.7 | 12% |
| width 64, 2 layers | 3 | 18.7 | 19.0 | 16% | 16.7 | 17.7 | 13% |
| width 64, 2 layers | 4 | 18.9 | 19.7 | 45% | 15.7 | 18.1 | 49% |
| width 64, 2 layers | 5 | 17.3 | 29.1 | 66% | 16.7 | 19.9 | 32% |
| width 256, 4 layers | 1 | 295 | 354 | 26% | 179 | 205 | 17% |
| width 256, 4 layers | 2 | 314 | 363 | 18% | 188 | 198 | 6% |
| width 256, 4 layers | 3 | 313 | 329 | 9% | 174 | 185 | 13% |
| width 256, 4 layers | 4 | 299 | 311 | 14% | 171 | 176 | 8% |
| width 256, 4 layers | 5 | 290 | 324 | 14% | 169 | 177 | 11% |
| width 512, 6 layers | 1 | 1,309 | 1,580 | 28% | 877 | 968 | 15% |
| width 512, 6 layers | 2 | 1,400 | 1,650 | 25% | 853 | 923 | 14% |
| width 512, 6 layers | 3 | 1,229 | 1,408 | 33% | 850 | 886 | 10% |
| width 512, 6 layers | 4 | 1,257 | 1,364 | 13% | 822 | 867 | 8% |
| width 512, 6 layers | 5 | 1,221 | 1,361 | 14% | 855 | 897 | 13% |

To repeat it, run this from a folder outside the repository, so that `import torch` finds PyTorch.
`REPO` is your copy of the repository, and `python` must be one that has PyTorch 2.6:

```sh
REPO=/path/to/bloodytorch
(cd $REPO && blood build --release torch.examples.bench.main -o /tmp/bench_bloodytorch)
python3 $REPO/bench/compare.py --rounds 5 --cpu 4 -- \
    bloodytorch=/tmp/bench_bloodytorch \
    "pytorch=python $REPO/bench/pytorch_bench.py --threads 1" -- train
```

## A very small model, and Hemera, 30 December 2026

[Hemera](https://github.com/aahmed-se/hemera) is another tensor library in Blood. Its `docs/CHECKS.md` has it
2.4 times faster than PyTorch in training, 8.4 in generation and 1.2 in validation, on a model of 26,784
parameters and an Apple M1 Pro. Those figures are for release 0.9.0 with Apple's Accelerate library doing the
matrix products and exponentials. The same table has its pure Blood backend at 1.5, 1.9 and 0.56 times
PyTorch's speed. The Accelerate figures need a Mac, so they weren't repeated here.

Hemera 0.60.0's own benchmark, `benchmarks/compare.py`, on the laptop described below: pure Blood backend, built
with Blood 0.0.22 for `x86-64-v3` (its default is generic x86-64), and PyTorch 2.16.0, one thread, pinned to
CPU 4. bloodytorch ran in turn with it for 3 rounds, on a model of the same size with batches of the same shape.
The fastest run, in milliseconds:

| Job | bloodytorch | Hemera, pure Blood | PyTorch 2.16 |
|---|---:|---:|---:|
| 20 updates | 28.2 | 67.4 | 128.9 |
| Loss of 7,032 tokens | 28.5 | 65.7 | 32.9 |
| 32 greedy tokens | 3.9 | 5.2 | 16.9 |

Not quite the same work: bloodytorch had made-up tokens, Adam instead of AdamW, and dropout on the embeddings and
attention weights too. In Hemera's benchmark a 512 x 512 product took its pure Blood backend 23 to 24 ms, and
PyTorch 3.4 to 4.0.

The `mini` part of `torch/examples/bench.blood` and `bench/pytorch_bench.py` now times these jobs, and `ops` has
causal self-attention with its four linear maps. From `bench/compare.py --rounds 5 --cpu 4`, with PyTorch 2.6.0:

| Case | bloodytorch min | PyTorch min | bloodytorch varied | PyTorch varied |
|---|---:|---:|---:|---:|
| mini-train, 20 updates (ms) | 29.5 | 341.7 | 27% | 43% |
| mini-validate, 7,032 tokens (ms) | 31.0 | 46.7 | 83% | 119% |
| mini-generate, 32 tokens (ms) | 4.0 | 16.2 | 67% | 33% |
| attention, 24 steps (us) | 870 | 948 | 15% | 20% |
| attention, 64 steps (us) | 2,636 | 2,633 | 137% | 14% |
| attention, 256 steps (us) | 32,320 | 27,251 | 92% | 75% |

The rounds varied a lot, so only large differences mean anything. At this size PyTorch spends most of
its time on calls, not arithmetic: larger models, in the section above, are the fairer comparison.

## Machine and builds

- 13th Gen Intel Core i5-13420H: 4 performance and 4 efficiency cores, 12 threads. AVX2, FMA
  and F16C; no AVX-512. WSL2 on Windows, so the host can steal time.
- Blood 0.0.25, `blood build --release` (`-O3`, CPU `x86-64-v3`). Blood keeps overflow and
  bounds checks in release builds.
- PyTorch 2.6.0+cu124 from conda, with MKL 2024.2 and AVX2 kernels, run with
  `torch.set_num_threads(n)`.
- Baseline: the version of 28 December 2026, before the blocked kernel. "Blocked": the 6x16 packed kernel (`torch/gemm.blood`).

## Repeatability

Pinned to one core (`taskset -c 2`), two runs of each program agree within 5% on 22 of 25
products. The exceptions: square 2048 on the baseline (+18%, at 2.4 s per run only 12 runs fit),
`w64-mix` blocked (15%), and `w512-ff-up` baseline (10%). Unpinned, runs differed by up to 45%.
Whole training steps are noisier: the same step varied by up to 75% between runs, so they are
measured interleaved, 3 rounds, and every round is listed.

## Matrix products, one thread

Microseconds, and GFLOPS for the blocked kernel and PyTorch. Pinned to one core.

| Product (batch x m x k x n) | Baseline us | Blocked us | Speedup | Blocked GFLOPS | PyTorch GFLOPS |
|---|---:|---:|---:|---:|---:|
| square 16 | 0.8 | 0.9 | 0.89 | 8.9 | 3.4 |
| square 64 | 34.0 | 14.2 | 2.39 | 36.8 | 68.2 |
| square 128 | 210 | 76.9 | 2.76 | 54.5 | 86.6 |
| square 256 | 1516 | 533 | 2.84 | 62.9 | 88.9 |
| square 512 | 12441 | 3565 | 3.49 | 75.2 | 91.1 |
| square 1024 | 133335 | 29396 | 4.54 | 73.0 | 82.4 |
| square 2048 | 2219232 | 253638 | 8.75 | 67.7 | 88.6 |
| w64 qkv 512x64x64 | 287 | 107 | 2.70 | 39.2 | 92.9 |
| w64 ff-up 512x64x256 | 812 | 267 | 3.06 | 62.7 | 92.9 |
| w64 ff-down 512x256x64 | 1085 | 426 | 2.57 | 39.3 | 91.4 |
| w64 head 512x64x1000 | 2968 | 909 | 3.34 | 72.0 | 93.7 |
| w64 scores 16x64x32x64 | 249 | 135 | 1.91 | 30.9 | 41.6 |
| w64 mix 16x64x64x32 | 336 | 176 | 1.90 | 20.2 | 61.6 |
| w256 qkv 512x256x256 | 3008 | 994 | 3.03 | 67.5 | 84.2 |
| w256 ff-up 512x256x1024 | 11975 | 3519 | 3.40 | 75.0 | 88.9 |
| w256 ff-down 512x1024x256 | 12666 | 3927 | 3.23 | 65.8 | 87.4 |
| w256 head 512x256x1000 | 11398 | 3457 | 3.30 | 75.0 | 92.9 |
| w256 scores 64x64x32x64 | 1040 | 606 | 1.72 | 27.6 | 83.3 |
| w256 mix 64x64x64x32 | 1127 | 762 | 1.48 | 22.0 | 88.6 |
| w512 qkv 512x512x512 | 12379 | 3544 | 3.49 | 75.7 | 86.3 |
| w512 ff-up 512x512x2048 | 67403 | 14601 | 4.62 | 71.8 | 79.8 |
| w512 ff-down 512x2048x512 | 63316 | 14476 | 4.37 | 74.1 | 84.7 |
| w512 head 512x512x1000 | 28939 | 6838 | 4.23 | 76.6 | 92.4 |
| w512 scores 128x64x32x64 | 2123 | 1248 | 1.70 | 26.8 | 83.2 |
| w512 mix 128x64x64x32 | 2282 | 1510 | 1.51 | 22.2 | 73.6 |

On one thread the blocked kernel reaches 75 to 90% of PyTorch on large products, with both matrices
in the plain layout. `Linear` multiplies by a transposed weight, which is slower: see
[below](#the-work-around-the-matrix-products). The kernel is weakest on
the small batched products of attention (`scores`, `mix`), at about a third of PyTorch.

## PyTorch with more threads

GFLOPS, unpinned. PyTorch defaults to 6 threads here; 12 is slower, because half of them are
hyperthreads or efficiency cores.

| Product | 1 thread | 6 threads | 12 threads |
|---|---:|---:|---:|
| square 512 | 60 | 60 | 118 |
| square 1024 | 89 | 282 | 229 |
| square 2048 | 85 | 298 | 186 |
| w512 ff-up | 83 | 278 | 108 |
| w512 scores | 79 | 220 | 17 |

## Training steps

GPT-style model, batch 8 of 64 tokens, vocabulary 1000, dropout 0.1, Adam with gradient
clipping. Parameter counts are identical in both libraries: 233,192, 3,688,936 and 19,973,096.
Milliseconds per step.

Each round runs the baseline, then the blocked kernel, then PyTorch on one thread. Unpinned.

| Model | Baseline, rounds 1 and 2 | Blocked, rounds 1 and 2 | PyTorch, 1 thread |
|---|---:|---:|---:|
| width 64, 2 layers | 81.6, 97.0 | 66.5, 73.0 | 28.7 |
| width 256, 4 layers | 1549, 1160 | 656, 842 | 270 |
| width 512, 6 layers | 6341, 6842 | 2554, 2648 | 1110 |

Between rounds, the blocked kernel makes a step 1.1 to 2.7 times faster, more for larger
models. PyTorch on one thread is still 2.3 to 2.4 times faster than that. Where the rest of
the time goes is in the profile below. The blocked kernel changes
the losses only in the last digits (0.70651335 against 0.70651305 at width 256), from adding in
another order.

PyTorch with 6 threads takes 15.2, 84.5 and 370 ms.

## Repeatability, with alternating builds

`bench/compare.py` runs the old build, the new build and PyTorch one after another, for 3
rounds, pinned to CPU 4. Each case's line shows the fastest run, the median, the 10th-to-90th
percentile spread, and how much the rounds' minimums and medians differ.

- Matrix products from size 64 up: the new kernel's minimum repeats within 5% in all 24 cases,
  and PyTorch's in all but square 64. The old kernel's minimum misses 5% on five of 24: square
  512 (5.3%), 1024 (14%) and 2048 (22%, where only 12 runs fit), and the w512 feed-forward
  products (6.6% and 8.2%). The new kernel's median repeats within 5% in 17 of 25 cases. Size
  16 is too short to time: its minimum varies 36 to 75%.
- Training steps don't reach 5%. Between rounds, the minimum varies 6 to 26% for Blood and 23 to
  116% for PyTorch, and the median varies by more.
- Why: this is WSL2. Linux pinning holds a program to one virtual CPU, but Windows decides which
  physical core runs that virtual CPU, and for how long. The fastest run of a 512 product is
  2.8 ms on every one of the 12 virtual CPUs. The median varies 2.9 to 4.4 ms between them, and
  differs again from one run to the next. A training step lasts 60 ms to 6 s, so few steps
  escape being interrupted. In 150 PyTorch steps of the smallest model, 54% ran within 25% of the
  fastest and the rest up to twice as long.
- So: compare products by their minimum, and treat differences in whole steps below about 25%
  as noise. For better numbers, run on Linux directly, or close other Windows programs and set
  the Windows power mode to best performance.

## Profile of one training step (new kernel, one thread)

Blood has no sampling profiler on this machine: `blood profile --sample` needs `perf` or a
`libprof.so` built from Blood's sources. So an instrumented copy of the library times every
operation's forward and backward computation, the zeroing of gradients, and the optimizer.
The rest of each step is autograd overhead. The copy is not committed. PyTorch's numbers come
from `torch.profiler` (`bench/pytorch_profile.py`), which slows a step by 10 to 20%. Both are
the mean of 10 (Blood) or 5 (PyTorch) steps, in milliseconds per step.

| | w64 Blood | w64 PyTorch | w256 Blood | w256 PyTorch | w512 Blood | w512 PyTorch |
|---|---:|---:|---:|---:|---:|---:|
| Step | 84.4 | 33.2 | 746 | 266 | 2640 | 1364 |
| Large matrix products | 14.9 | 8.8 | 245 | 151 | 1154 | 911 |
| Small batched products (attention) | 3.1 | 1.0 | 35.0 | 8.0 | 100 | 24.5 |
| Softmax, exp, activations, loss | 41.9 | 4.6 | 216 | 17.3 | 573 | 72.3 |
| Other elementwise (norms, add, mul, dropout, embedding) | 18.6 | 5.0 | 152 | 29.5 | 422 | 79.1 |
| Allocation and copies | 3.0 | 2.8 | 38.8 | 14.9 | 108 | 34.1 |
| Autograd and framework overhead | 0.2 | 8.1 | 6.0 | 22.1 | 15.8 | 46.4 |
| Optimizer (clipping and Adam) | 2.4 | 2.9 | 50.7 | 22.6 | 256 | 196 |

- In Blood, "allocation and copies" is the transposes, reshapes, slices and head repeats, plus
  zeroing the gradients. Allocating each operation's output is counted in that operation. From
  `blood profile --alloc`, a step of w256 allocates 328 MiB in 6,400 allocations. 117 MiB of
  that is gradients, whose zeroing takes 9.7 ms. At the same rate, the remaining 211 MiB would
  take about 16 ms, or 2% of the step.
- In Blood, the large products take 17 to 44% of the step, and backward takes twice as long as
  forward. GELU alone takes 18 to 24%: 573 ms of the w512 step is GELU and loss, against 72 ms
  in PyTorch. At w64, the cross-entropy over 1,000 words adds 23%. Attention's softmax takes
  about 3%.
- PyTorch spends more in autograd and Python overhead (24% at w64), and Blood almost none.

## Small-product cutoff

The cutoff counts one matrix: `m * k * n` of a single matrix, below 32768. A batched product
loops over its matrices, and each one is judged alone. Every product of training's attention is
a 64x32x64 or 64x64x32 matrix (131,072), so all of them go to the blocked kernel, forward and
both gradients. Generating with a cache multiplies a single query row (1x32x64, 2,048), which
stays on the small loops.

Measured with both paths on the same shape, in the instrumented copy: time on the small loops
divided by time on the blocked kernel. Above 1, the blocked kernel is faster. Each call includes
the blocked kernel's packing and its buffer allocation. Two runs agreed within 0.1 in all but one
case.

| Shape (m x k x n) | m k n | forward | grad-left | grad-right | path now |
|---|---:|---:|---:|---:|---|
| 4 x 4 x 4 | 64 | 0.39 | 0.34 | 0.53 | small |
| 8 x 8 x 8 | 512 | 0.32 | 0.46 | 0.45 | small |
| 12 x 12 x 12 | 1,728 | 1.07 | 1.10 | 1.06 | small |
| 16 x 16 x 16 | 4,096 | 1.32 | 0.87 | 1.79 / 1.20 | small |
| 20 x 20 x 20 | 8,000 | 1.34 | 1.08 | 1.25 | small |
| 24 x 24 x 24 | 13,824 | 0.91 | 0.83 | 0.99 | small |
| 28 x 28 x 28 | 21,952 | 1.40 | 1.24 | 1.41 | small |
| 32 x 32 x 32 | 32,768 | 1.36 | 1.02 | 1.45 | blocked |
| 64 x 64 x 64 | 262,144 | 2.16 | 1.42 | 2.00 | blocked |
| 128 x 128 x 128 | 2,097,152 | 2.76 | 1.80 | 2.61 | blocked |
| attention scores 64 x 32 x 64 | 131,072 | 2.00 | 1.06 | 1.79 | blocked |
| attention mix 64 x 64 x 32 | 131,072 | 1.67 | 1.81 | 1.78 | blocked |
| generating, scores 1 x 32 x 64 | 2,048 | 0.19 | 0.06 | 0.36 | small |
| generating, mix 1 x 64 x 32 | 2,048 | 0.22 | 0.08 | 0.44 | small |
| 64 x 8 x 64 | 32,768 | 1.67 | 0.38 | 1.21 | blocked |
| 8 x 64 x 64 | 32,768 | 1.02 | 0.40 | 1.54 | blocked |
| 64 x 64 x 8 | 32,768 | 1.18 | 4.58 | 1.23 | blocked |
| 16 x 32 x 64 | 32,768 | 1.43 | 0.58 | 1.65 | blocked |
| 128 x 16 x 32 | 65,536 | 1.96 | 0.98 | 1.63 | blocked |

- The size alone doesn't decide it. On square shapes the blocked kernel already wins from 12
  up, except at 24, where 24 columns fill one and a half panels of 16. But at the current
  cutoff it loses `grad-left` by 2 to 2.6 times when the output has few columns (8 x 64 x 64,
  64 x 8 x 64). That gradient packs the transpose of B one value at a time.
- Attention's products are on the right path today: blocked is 1.06 to 2.0 times faster.

## Elementwise operations 8 at a time

`torch/lanes.blood` computes `exp`, `tanh`, `erfc` and the logistic function 8 lanes at a time,
with polynomials: within 4 ulps of `std` for `exp` and `tanh`, and 4e-7 for `erfc`. Activations
and their slopes, softmax, the cross-entropy loss, the sums of LayerNorm, and add, sub, mul and
scale with their gradients all go through it. Every PyTorch fixture still passes at rtol 1e-5
and atol 1e-6.

From `bench/compare.py`, 3 rounds, pinned to CPU 4. "Old" is the version of 29 December 2026
before the 8-lane math, with only the new `bench.blood`. Microseconds for the `ops` cases, which run forward and then backward
through the sum of the output on 512 rows. Milliseconds for training steps, as in the table above.

| Case | Old min | New min | PyTorch min | Old median | New median | PyTorch median |
|---|---:|---:|---:|---:|---:|---:|
| op gelu 512x1024 (us) | 29984 | 3532 | 1266 | 39562 | 4984 | 3094 |
| op softmax 512x1024 (us) | 11725 | 4031 | 977 | 16228 | 5459 | 2063 |
| op add-row 512x1024 (us) | 4842 | 2434 | 481 | 6266 | 3762 | 985 |
| op cross-entropy 512x1000 (us) | 11816 | 1077 | 1117 | 14981 | 1549 | 1950 |
| train w64-l2 (ms) | 53.7 | 22.3 | 17.1 | 58.5 | 25.8 | 19.6 |
| train w256-l4 (ms) | 475 | 328 | 181 | 519 | 363 | 217 |
| train w512-l6 (ms) | 1925 | 1388 | 840 | 2299 | 1518 | 949 |

- At their fastest runs, GELU is 8.5 times faster, softmax 2.9, add-row 2.0 and cross-entropy 11.
  Cross-entropy is now as fast as PyTorch's.
- A training step is 1.4 to 2.4 times faster. In this version, PyTorch on one thread took 1.3 to 1.8 times
  less, down from 2.3 to 3.1 for the old build in the same rounds. Rounds varied by 10 to 43%,
  so treat these figures as rough.
- The losses change in the last digits only: 0.7065133 against 0.7065135 at w256.
  `char_lm transformer --steps 100` prints the same text, with losses that agree to 7 digits.
- Behind PyTorch in this version: GELU (2.8 times), softmax (4.1) and add-row (5.1). The next section
  changed all three. These cases include a scalar `sum` backward and fresh, zeroed outputs; neither is measured apart yet.

## The work around the matrix products

The next round, measured against the 8-lane build above, both on 29 December 2026:

- LayerNorm and RmsNorm, forward and backward, softmax's gradient, `sum`, and dropout run 8 at a
  time. Dropout hashes 8 indices at once on `simd<u32, 8>`, and keeps exactly the elements it
  kept before.
- The causal mask works a row at a time, with no division per element.
- Transpose, slice, concat, embedding and repeated heads copy whole runs.
- Adam and gradient clipping run 8 at a time, with every parameter bit for bit as before.
- Each matrix-product node packs into one set of buffers for its whole batch, instead of
  allocating three per matrix. A transposed operand is packed in the order it is stored in.
- Adding the softmax straight into the cross-entropy gradient, without copying each row, measured
  slower (1476 against 1272 us at the median), so that gradient is as it was.

Training steps from `bench/compare.py`, 5 rounds, pinned to CPU 4, in milliseconds:

| Case | Before min | After min | PyTorch min | Before median | After median | PyTorch median |
|---|---:|---:|---:|---:|---:|---:|
| train w64-l2 | 23.0 | 17.0 | 15.7 | 25.1 | 20.1 | 21.6 |
| train w256-l4 | 339 | 292 | 174 | 428 | 339 | 200 |
| train w512-l6 | 1392 | 1208 | 818 | 1529 | 1471 | 955 |

The `ops` cases, 3 rounds, in microseconds: GELU went from 3792 to 1922 at the minimum (PyTorch
1295), softmax from 4027 to 1390 (1021) and add-row from 2431 to 856 (520). These now include the
8-lane `sum` backward.

The profile, made the same way as the one above, in milliseconds per step (the mean of 10):

| | w256 before | w256 after | w512 before | w512 after |
|---|---:|---:|---:|---:|
| Step | 370 | 319 | 1776 | 1455 |
| `MatmulT` (`Linear`), forward and backward | 183 | 175 | 1067 | 970 |
| `Matmul` (attention) | 26.6 | 23.2 | 98.0 | 79.5 |
| Add | 24.8 | 24.8 | 110 | 85.9 |
| Activations | 14.0 | 14.2 | 49.6 | 44.9 |
| Transpose | 13.5 | 11.8 | 54.0 | 42.8 |
| Dropout | 20.3 | 9.1 | 71.7 | 31.9 |
| Reshape | 8.5 | 8.5 | 34.2 | 29.4 |
| Softmax | 8.4 | 6.0 | 30.9 | 21.0 |
| LayerNorm | 15.0 | 6.0 | 47.6 | 19.5 |
| Causal mask | 11.1 | 4.8 | 38.2 | 17.6 |
| Zeroing gradients | 7.9 | 8.3 | 15.7 | 13.4 |
| Clipping | 9.5 | 2.3 | 52.0 | 14.5 |
| Adam | 15.0 | 13.0 | 74.0 | 52.4 |
| Everything else | 12.5 | 12.3 | 33.2 | 32.5 |

- At the minimum, PyTorch on one thread took 1.1 to 1.7 times less per step in this version, against 1.5
  to 2.0 times less for the build before.
- `Linear` layers use `MatmulT`, which multiplies by a transposed weight, and that is now 55 to
  67% of a step. It ran at about 55 GFLOPS before this round, against 74 and 88 for the plain
  square products of 256 and 512 in this build. So the large products are close to PyTorch's
  speed only in the plain layout.
  Its time fell 4 to 9% with this round, from the packing changes. Closing the rest needs work
  in `torch/gemm.blood` (packing a transposed operand straight into a tile), or storing the
  weights the other way round, which would change the layout of saved files and of the weights
  taken from PyTorch.
- The losses change in the last digits only: 0.70651346 against 0.7065133 at w256, and
  0.075649604 against 0.075649545 at w512. `char_lm transformer --steps 100` prints the same
  text, and its last loss is 0.32101494 against 0.3210149.
- Rounds varied by up to 68% between runs at the minimum, so treat single figures as rough. The
  medians move the same way as the profile, by less at w512 (4% against 18%).

## Before and after the 8-lane work

The version of 29 December 2026 before any 8-lane work, against the same version with all of it.
From `bench/compare.py --rounds 5 --cpu 4`, which alternates the two builds, in milliseconds:

| Case | Before min | After min | Faster by | Before median | After median | Faster by |
|---|---:|---:|---:|---:|---:|---:|
| train w64-l2 | 53.3 | 16.9 | 68% | 57.1 | 19.7 | 66% |
| train w256-l4 | 480 | 283 | 41% | 531 | 308 | 42% |
| train w512-l6 | 1924 | 1251 | 35% | 2045 | 1375 | 33% |

"Faster by" is the time saved as a share of the time before. The losses after 12 steps agree to
6 or 7 digits: 5.9381046 against 5.938104 at w64, 0.7065135 against 0.70651346 at w256, and
0.07564946 against 0.075649604 at w512.

Of that, the second round alone (the table in the section above)
saved 26% at w64, 14% at w256 and 13% at w512 at the minimum, and 20%, 21% and 4% at the median.

## A backward pass that frees its buffers

The version of 30 December 2026 above, against the same with these changes:

- `Tape.backward_params`, which the training steps now use, frees each value and gradient after its last use.
- A gradient starts empty rather than as zeros. The first thing added to it is moved or copied there if it is
  as large.
- `rotary` computes its sines and cosines once per tape, and turns 8 pairs at a time.

From `bench/compare.py --cpu 4`, which alternates both builds and PyTorch 2.6 on one thread, in milliseconds:

| Case | Rounds | Before min | After min | PyTorch min | Before median | After median | PyTorch median |
|---|---:|---:|---:|---:|---:|---:|---:|
| train w64-l2 | 5 | 18.4 | 16.3 | 17.5 | 21.7 | 19.4 | 24.6 |
| train w256-l4 | 4 | 323 | 190 | 192 | 427 | 266 | 234 |
| train w512-l6 | 3 | 1,581 | 992 | 998 | 1,809 | 1,238 | 1,178 |

Between rounds the minimums varied by 10 to 16% before, 11 to 30% after, and 3 to 65% in PyTorch, so "level with
PyTorch at the minimum" is as much as this shows. Other runs of the two builds at w256 and w512 saved 28 to 37%.

Most of that comes from memory. Linux hands out a large buffer page by page on first use, and takes it back when
it is freed. Buffers that are freed early are used again instead. Totals for 12 steps and building the model:

| Case | Page faults before | After | System time before | After | Peak memory before | After |
|---|---:|---:|---:|---:|---:|---:|
| train w64-l2 | 14,160 | 7,090 | 0.02 s | 0.00 s | 42 MB | 24 MB |
| train w256-l4 | 1,023,967 | 79,587 | 1.45 s | 0.10 s | 272 MB | 154 MB |
| train w512-l6 | 3,120,637 | 148,313 | 4.93 s | 0.22 s | 930 MB | 559 MB |

A model of 26,784 parameters (width 32, 2 layers, rotary positions, 24 tokens) gained less: 5% in training, 3% in
computing the loss and 9 to 10% in generation. An identical copy of the old build stayed within 1% of it.

`char_lm` with a Transformer, with rotary positions, dropout and experts, and with an LSTM and an RNN, saved the same
bytes after 100 steps as before.

## Causal attention that skips hidden keys

The version of the section above, against the same with `Tape.causal_weights`, which `torch.models.Attention` now uses
for causal attention without padding. It replaces six operations (repeat, transpose, product, scale, mask and
softmax) and leaves out the keys that a query doesn't see. Both builds ran in random order, pinned to CPU 4. The
fastest run and the median of the runs' fastest, in milliseconds:

| Case | Runs | Before min | After min | Faster by | Before median | After median | Faster by |
|---|---:|---:|---:|---:|---:|---:|---:|
| attention, 24 steps | 4 | 0.859 | 0.786 | 9% | 0.865 | 0.795 | 8% |
| attention, 64 steps | 4 | 2.62 | 2.31 | 12% | 2.69 | 2.44 | 9% |
| attention, 256 steps | 4 | 23.6 | 17.2 | 27% | 24.6 | 17.8 | 28% |
| train w64-l2 | 20 | 16.6 | 16.5 | 1% | 18.3 | 18.3 | 0% |
| train w256-l4 | 8 | 235 | 224 | 5% | 241 | 236 | 2% |
| train w512-l6 | 3 | 1,159 | 1,058 | 9% | 1,227 | 1,275 | -4% |

The attention cases include their four linear maps, forward and backward. Whole steps have only 64 tokens, where
most time goes to linear maps, so they gain little, and w512 is too noisy to say. The model of 26,784 parameters
stayed within 3%. The GPU takes the same time as before, within its variation between runs.

A first version multiplied small heads one query and key at a time, and made that small model 8 to 14% slower. Heads
below the small-product cutoff are now multiplied 8 keys at a time.

## Generation from the last position only

`Decoder` now gives `LanguageModel.next_logits` the last position only: in the last block, earlier positions stop at their
keys and values. Generating 32 tokens with the model of 26,784 parameters, whose context is full from the start, so that
each token recomputes all 24 positions. 25 runs per build in random order, pinned to CPU 4, in milliseconds:

| Version | Min | Median |
|---|---:|---:|
| 30 December 2026, before the three sections above | 3.78 | 3.86 |
| with `causal_weights` | 3.38 | 3.48 |
| with the last position only | 2.16 | 2.20 |

With 2 layers, this skips nearly half of the feed-forward work; with more layers it skips less. It also helps the first
call on a prompt. It changes nothing for a cached call with one new token.

## Several threads

`torch.threads.train_step` against `LanguageModel.train_step`, in turn in the same program
(`torch/examples/bench_threads.blood`), not pinned. The fastest of 8 steps, in milliseconds. This is the first version,
which shared products of 8 million multiplications or more among all threads:

| Threads | Width 64, alone | shared | Width 256, alone | shared | Width 512, alone | shared |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 21.7 | 21.3 | 209 | 151 | 1,114 | 688 |
| 4 | 23.1 | 22.7 | 211 | 130 | 1,070 | 511 |
| 6 | 23.0 | 21.6 | 201 | 133 | 1,088 | 578 |
| 12 | 24.2 | 26.2 | 199 | 163 | 1,113 | 555 |

4 threads, as many as this laptop has fast cores, make a step 1.6 times faster at width 256 and 2.1 at 512. At width
64 threads don't help, and 12 could make it 8% slower. 12 is what Blood uses here unless `BLOOD_THREADS` says otherwise.
PyTorch gained more from 6 threads in the older [training steps](#training-steps): 3.2 and 3.0 times. Here only matrix
products are shared.

Single products with 4 threads were 1.7 to 2.8 times faster from 2 to 8 million multiplications and 2.6 to 3.3
times from 30 million on; below 1 million they were slower. Whole steps need more: sharing everything from 2 million
on made steps at width 64 13 to 25% slower with 12 threads, and from 8 million on, as in the table, still 8%. So each
thread now gets at least 16 million, and products below 32 million stay on one thread. The newest figures are in
[Before, after and PyTorch](#before-after-and-pytorch-30-december-2026).

## Small matrix products

Two changes for products just under the size at which packing used to start, 32,768 multiplications:

- `pack_b` copies a transposed matrix in blocks of 8 by 8 instead of one column at a time.
- A smaller product is packed too if it fills its tiles (`fills_tiles` in `torch/kernels.blood`). The rule is fitted to
  timings of 315 shapes in the three layouts. By those timings it makes them 15% faster on average, and the worst
  shape 11% slower.

One thread, builds in random order, pinned to CPU 4. The fastest run and the median, in milliseconds:

| Case | Runs | Before min | After min | Faster by | Before median | After median | Faster by |
|---|---:|---:|---:|---:|---:|---:|---:|
| 26,784 parameters, 20 updates | 22 | 26.2 | 25.6 | 3% | 26.9 | 26.0 | 3% |
| 26,784 parameters, validation | 22 | 27.0 | 26.6 | 1% | 27.6 | 27.2 | 1% |
| 26,784 parameters, 32 tokens | 22 | 2.16 | 1.97 | 9% | 2.20 | 2.00 | 9% |
| train w64-l2 | 5 | 16.5 | 15.8 | 4% | 16.6 | 16.4 | 1% |
| train w256-l4 | 5 | 202 | 190 | 6% | 210 | 202 | 3% |

Attention over 24, 64 and 256 tokens became 11%, 5% and 3% faster (fastest of 5 runs). Operations without a matrix
product stayed within 3%.

In 5 more rounds with nothing else running, generation was 1.09, 1.12, 1.12, 1.05 and 1.09 times faster.

The aim was 5% on the small model. Only generation reaches it, because recomputing 24 tokens uses products of just
this size. For validation, the blocks alone did slightly better: 2%.

## Where a step goes now

The fastest of 10 steps with the first version of `torch.threads`, timing every matrix product in a scratch copy:

| Threads | Width | Step | Matrix products | Clipping and Adam | Everything else |
|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 17.2 ms | 58% | 2% | 39% |
| 1 | 256 | 219 ms | 73% | 5% | 23% |
| 1 | 512 | 1,052 ms | 79% | 4% | 16% |
| 4 | 64 | 14.5 ms | 54% | 2% | 43% |
| 4 | 256 | 103 ms | 58% | 7% | 36% |
| 4 | 512 | 494 ms | 62% | 7% | 31% |

Matrix products still take the most time with 4 threads, so the other operations stay on one thread for now.
