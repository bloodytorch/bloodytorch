"""Runs several benchmark programs in turn, round after round, and summarizes each case.

    python3 bench/compare.py --rounds 3 --cpu 4 -- old=/path/bench_old new=/path/bench_new \
        "pytorch=python bench/pytorch_bench.py" -- matmul square

Each program gets the arguments after the second `--` and must print lines in the form of
`torch/examples/bench.blood`. In every round the programs run one after another, pinned to
`--cpu` with `taskset`, so a slow spell of the machine hits all of them alike. For each case and
program the summary gives the fastest run of all rounds, the median of the rounds' medians, and
how much the rounds' minimums and medians differ: (largest - smallest) / smallest.

Raw output is appended to `--log`, one block per run, so nothing measured is lost.
"""

import argparse
import re
import shlex
import statistics
import subprocess
import sys

LINE = re.compile(r"^(?P<name>.+?): min (?P<min>[\d.]+) us, median (?P<median>[\d.]+) us, spread (?P<spread>[\d.]+)%, (?P<runs>\d+) runs")


def parse(text):
    out = {}
    for line in text.splitlines():
        m = LINE.match(line)
        if m:
            out[m["name"]] = (float(m["min"]), float(m["median"]), float(m["spread"]))
    return out


def variation(xs):
    return 100 * (max(xs) - min(xs)) / min(xs)


def main():
    argv = sys.argv[1:]
    if argv.count("--") < 2:
        sys.exit(__doc__)
    first = argv.index("--")
    second = argv.index("--", first + 1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--cpu", default="4")
    parser.add_argument("--log", default="compare.log")
    opts = parser.parse_args(argv[:first])
    programs = [p.split("=", 1) for p in argv[first + 1:second]]
    bench_args = argv[second + 1:]

    results = {}  # (label, case) -> list of (min, median, spread), one per round
    with open(opts.log, "a") as log:
        for r in range(opts.rounds):
            for label, command in programs:
                cmd = ["taskset", "-c", opts.cpu] + shlex.split(command) + bench_args
                done = subprocess.run(cmd, capture_output=True, text=True)
                log.write(f"### round {r + 1} {label}: {' '.join(cmd)}\n{done.stdout}{done.stderr}\n")
                log.flush()
                if done.returncode != 0:
                    sys.exit(f"{label} failed in round {r + 1}:\n{done.stderr}")
                for case, values in parse(done.stdout).items():
                    results.setdefault((label, case), []).append(values)

    cases = list(dict.fromkeys(case for _, case in results))
    labels = [label for label, _ in programs]
    print(f"{opts.rounds} rounds, pinned to CPU {opts.cpu}. Times in us; variation is between rounds.")
    print(f"{'case':44s} {'program':8s} {'min':>11s} {'median':>11s} {'min var':>8s} {'med var':>8s} {'spread':>7s}")
    for case in cases:
        for label in labels:
            rounds = results.get((label, case))
            if not rounds:
                continue
            mins = [x[0] for x in rounds]
            meds = [x[1] for x in rounds]
            spread = statistics.median(x[2] for x in rounds)
            print(f"{case:44s} {label:8s} {min(mins):11.1f} {statistics.median(meds):11.1f} {variation(mins):7.1f}% {variation(meds):7.1f}% {spread:6.1f}%")


if __name__ == "__main__":
    main()
