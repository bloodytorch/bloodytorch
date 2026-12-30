"""PyTorch's side of `torch/examples/bench.blood`: the same cases, warm-up and statistics, and
lines in the same form.

    cd /tmp && python /path/to/bloodytorch/bench/pytorch_bench.py --threads 1 [matmul|shapes|ops|train] [NAME_PART]

Run it from any folder but the repository's root, so that `import torch` finds PyTorch rather
than this repository's `torch/` folder.
"""

import argparse
import statistics
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

WARMUP = 2
RUNS = 10
VOCAB = 1000
BATCH = 8
CONTEXT = 64


BUDGET_NS = 1_000_000_000
MAX_RUNS = 500


def run_times(fn, adaptive=True):
    """At least `RUNS` timings, and as many as fit in `BUDGET_NS` if `adaptive`, sorted."""
    times = []
    i = 0
    while i < WARMUP + RUNS or (adaptive and sum(times) < BUDGET_NS and len(times) < MAX_RUNS):
        start = time.perf_counter_ns()
        fn()
        took = time.perf_counter_ns() - start
        if i >= WARMUP:
            times.append(took)
        i += 1
    return sorted(times)


def report(name, times, extra):
    """`name: min .. us, median .. us, spread ..%, N runs`, then `extra`, as bench.blood prints."""
    n = len(times)
    median = statistics.median(times)
    p10, p90 = times[n // 10], times[(9 * n) // 10 - (1 if n % 10 == 0 else 0)]
    print(f"{name}: min {times[0] / 1000:.1f} us, median {median / 1000:.1f} us, spread {100 * (p90 - p10) / median:.1f}%, {n} runs{extra}")


def time_matmul(name, batch, m, k, n, shared):
    g = torch.Generator().manual_seed(7)
    lead = [] if batch == 1 else [batch]
    a = torch.randn(lead + [m, k], generator=g)
    b = torch.randn([k, n] if shared else lead + [k, n], generator=g)
    times = run_times(lambda: torch.matmul(a, b))
    gflops = 2 * batch * m * n * k / times[0]
    report(f"matmul {name} {batch}x{m}x{k}x{n}", times, f", {gflops:.1f} GFLOPS at min")


def time_op(name, rows, cols, op):
    """`op` on a `[rows, cols]` input and a `[cols]` row, forward and then backward through the sum of its output."""
    g = torch.Generator().manual_seed(3)

    def run():
        x = torch.randn(rows, cols, generator=g, requires_grad=True)
        r = torch.randn(cols, generator=g, requires_grad=True)
        start = time.perf_counter_ns()
        op(x, r).sum().backward()
        return time.perf_counter_ns() - start

    times = []
    i = 0
    while i < WARMUP + RUNS or (sum(times) < BUDGET_NS and len(times) < MAX_RUNS):
        took = run()
        if i >= WARMUP:
            times.append(took)
        i += 1
    report(f"op {name} {rows}x{cols}", sorted(times), "")


class Block(nn.Module):
    """A pre-norm GPT-2 block, as `torch.nn.Decoder` builds with its default settings."""

    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.attn_norm = nn.LayerNorm(width, eps=1e-5)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        self.ff_norm = nn.LayerNorm(width, eps=1e-5)
        self.up = nn.Linear(width, 4 * width)
        self.down = nn.Linear(4 * width, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        b, t, w = x.shape
        h = self.attn_norm(x)
        split = lambda y: y.view(b, t, self.heads, w // self.heads).transpose(1, 2)
        q, k, v = split(self.query(h)), split(self.key(h)), split(self.value(h))
        # Written out, as the Blood library computes it, rather than a fused attention kernel.
        scores = q @ k.transpose(-1, -2) / (w // self.heads) ** 0.5
        mask = torch.ones(t, t, dtype=torch.bool).triu(1)
        weights = self.drop(scores.masked_fill(mask, float("-inf")).softmax(-1))
        attended = (weights @ v).transpose(1, 2).reshape(b, t, w)
        x = x + self.drop(self.out(attended))
        x = x + self.drop(self.down(F.gelu(self.up(self.ff_norm(x)))))
        return x


class Model(nn.Module):
    def __init__(self, width, layers, dropout):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, width)
        self.positions = nn.Embedding(CONTEXT, width)
        self.blocks = nn.ModuleList(Block(width, width // 32, dropout) for _ in range(layers))
        self.out_norm = nn.LayerNorm(width, eps=1e-5)
        self.head = nn.Linear(width, VOCAB)
        self.drop = nn.Dropout(dropout)

    def forward(self, ids):
        x = self.drop(self.embed(ids) + self.positions(torch.arange(ids.shape[1])))
        for b in self.blocks:
            x = b(x)
        return self.head(self.out_norm(x))


def time_training(width, layers):
    torch.manual_seed(1)
    model = Model(width, layers, 0.1)
    count = sum(p.numel() for p in model.parameters())
    ids = torch.tensor([i * i * 31 % VOCAB for i in range(BATCH * CONTEXT)]).view(BATCH, CONTEXT)
    targets = torch.tensor([(i + 1) * (i + 1) * 31 % VOCAB for i in range(BATCH * CONTEXT)])
    opt = torch.optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-8)
    loss = [0.0]

    def step():
        opt.zero_grad()
        value = F.cross_entropy(model(ids).view(-1, VOCAB), targets)
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        loss[0] = value.item()

    times = run_times(step, adaptive=False)
    report(f"train w{width}-l{layers}", times, f", {count} parameters, loss after {WARMUP + RUNS} steps {loss[0]:.4f}")


def run(part, wanted):
    rows = BATCH * CONTEXT
    with torch.no_grad():
        if part in ("all", "matmul"):
            for s in [16, 64, 128, 256, 512, 1024, 2048]:
                if wanted(f"square-{s}"):
                    time_matmul(f"square-{s}", 1, s, s, s, True)
        if part in ("all", "shapes"):
            for w in [64, 256, 512]:
                heads = w // 32
                cases = [("qkv", 1, rows, w, w, True), ("ff-up", 1, rows, w, 4 * w, True), ("ff-down", 1, rows, 4 * w, w, True),
                         ("head", 1, rows, w, VOCAB, True), ("scores", BATCH * heads, CONTEXT, 32, CONTEXT, False),
                         ("mix", BATCH * heads, CONTEXT, CONTEXT, 32, False)]
                for name, *shape in cases:
                    if wanted(f"w{w}-{name}"):
                        time_matmul(f"w{w}-{name}", *shape)
    if part in ("all", "ops"):
        targets = torch.tensor([(i + 1) * (i + 1) * 31 % VOCAB for i in range(rows)])
        cases = [("gelu", 1024, lambda x, r: F.gelu(x)), ("softmax", 1024, lambda x, r: x.softmax(-1)),
                 ("add-row", 1024, lambda x, r: x + r), ("cross-entropy", VOCAB, lambda x, r: F.cross_entropy(x, targets))]
        for name, cols, op in cases:
            if wanted(name):
                time_op(name, rows, cols, op)
    if part in ("all", "train"):
        for w, layers in [(64, 2), (256, 4), (512, 6)]:
            if wanted(f"w{w}"):
                time_training(w, layers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("part", nargs="?", default="all", choices=["all", "matmul", "shapes", "ops", "train"])
    parser.add_argument("name_part", nargs="?", default="")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    print(f"# PyTorch {torch.__version__}, {torch.get_num_threads()} threads")
    run(args.part, lambda name: args.name_part in name)


if __name__ == "__main__":
    main()
