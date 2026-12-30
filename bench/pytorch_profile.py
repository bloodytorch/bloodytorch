"""Where one PyTorch training step spends its time, in the categories of the profile in `bench/results.md`.

    cd /tmp && python /path/to/bloodytorch/bench/pytorch_profile.py --threads 1

It trains the model of `bench/pytorch_bench.py` for a few warm-up steps, then profiles
`--steps` steps with `torch.profiler` and sorts the self time of every operator into a category.
Time that no operator accounts for (Python, the dispatcher, the autograd engine between
operators) is "autograd and framework overhead".
"""

import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, record_function

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pytorch_bench as pb  # noqa: E402

CATEGORIES = [
    "large matrix products",
    "small batched products",
    "softmax, exp, activations",
    "other elementwise",
    "allocation and copies",
    "autograd and framework overhead",
    "optimizer",
]

MATMUL = {"aten::mm", "aten::addmm", "aten::bmm", "aten::baddbmm"}
ACTIVATION = ("softmax", "gelu", "exp", "log_softmax", "nll_loss", "cross_entropy", "tanh", "erf")
COPIES = ("empty", "zeros", "zero_", "fill_", "copy_", "clone", "contiguous", "resize_", "to", "_to_copy", "ones", "new_", "detach")


def category(event, ancestors, shapes):
    names = [a.name for a in ancestors]
    if any(n.startswith("Optimizer.step") or n == "clip_grad_norm" for n in names):
        return "optimizer"
    name = event.name
    if name in MATMUL:
        # A batched product of attention has a batch dimension on both sides.
        return "small batched products" if name in ("aten::bmm", "aten::baddbmm") else "large matrix products"
    short = name.replace("aten::", "")
    if any(short.startswith(a) or short.startswith("_" + a) for a in ACTIVATION):
        return "softmax, exp, activations"
    if any(short == c or short.startswith(c + "_") or short.startswith("_" + c) for c in COPIES):
        return "allocation and copies"
    if name.startswith("aten::"):
        return "other elementwise"
    return "autograd and framework overhead"


def leaves(events):
    """Each operator with its ancestors; self time already excludes its children."""
    for e in events:
        chain = []
        p = e.cpu_parent
        while p is not None:
            chain.append(p)
            p = p.cpu_parent
        yield e, chain


def profile_model(width, layers, steps):
    torch.manual_seed(1)
    model = pb.Model(width, layers, 0.1)
    ids = torch.tensor([i * i * 31 % pb.VOCAB for i in range(pb.BATCH * pb.CONTEXT)]).view(pb.BATCH, pb.CONTEXT)
    targets = torch.tensor([(i + 1) * (i + 1) * 31 % pb.VOCAB for i in range(pb.BATCH * pb.CONTEXT)])
    opt = torch.optim.Adam(model.parameters(), lr=0.001)

    def step():
        opt.zero_grad()
        loss = F.cross_entropy(model(ids).view(-1, pb.VOCAB), targets)
        loss.backward()
        with record_function("clip_grad_norm"):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    for _ in range(3):
        step()
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
        started = time.perf_counter_ns()
        for _ in range(steps):
            step()
        wall_us = (time.perf_counter_ns() - started) / 1000
    totals = dict.fromkeys(CATEGORIES, 0.0)
    for e, chain in leaves(prof.events()):
        totals[category(e, chain, e.input_shapes)] += e.self_cpu_time_total
    # Time between operators: the rest of the wall time.
    accounted = sum(totals.values())
    totals["autograd and framework overhead"] += max(0.0, wall_us - accounted)
    return wall_us / steps, totals, wall_us


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    print(f"# PyTorch {torch.__version__}, {torch.get_num_threads()} threads, {args.steps} profiled steps per model")
    for width, layers in [(64, 2), (256, 4), (512, 6)]:
        per_step, totals, wall = profile_model(width, layers, args.steps)
        print(f"train w{width}-l{layers}: {per_step / 1000:.1f} ms per step while profiled")
        for c in CATEGORIES:
            print(f"  {c:34s} {100 * totals[c] / wall:5.1f}%")


if __name__ == "__main__":
    main()
