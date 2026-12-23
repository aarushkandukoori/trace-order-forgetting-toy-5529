"""Entry point for a toy illustration on synthetic data.

Question asked of the toy: if a model is fine tuned (SFT) on the successful
traces of a toy RL run, does keeping those traces in the order the RL run
produced them change how much it forgets, compared with shuffling them?

The sweep shuffles the trace stream only inside blocks of growing size.
Block size 1 keeps the exact temporal order. Block size "all" is a full shuffle.
Same traces, same number of updates, same learning rate. Only the order changes.

Inspired by Shen et al., Endogenous Forgetting in RL Post-Training
(arXiv:2611.35529). This is a toy on synthetic data generated here. It does not
reproduce or test any result from that paper.

Run from the repo root with:  python3 src/run_demo.py
Needs only Python 3. matplotlib is optional (used for a nicer figure if present).
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import plotting  # noqa: E402
import toy_rl  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
WORLDS = [0, 1, 2]          # independent synthetic worlds (task and RL seeds)
SHUFFLE_SEEDS = 2           # shuffles per block size (block 1 needs only one)
BLOCKS = [("1", 0.0), ("1/64", 1.0 / 64), ("1/16", 1.0 / 16), ("1/4", 0.25), ("all", 1.0)]
K_LARGE = 32                # pass@k used as a coverage measure
N_CHUNKS = 10               # tenths of the trace stream for the curriculum panel


def mean(v):
    """Plain average, 0 for an empty list."""
    return sum(v) / len(v) if v else 0.0


def block_size(n, frac):
    """Block size in traces for a stream of n traces (frac 0 means exact order)."""
    if frac == 0.0:
        return 1
    return max(1, int(round(n * frac)))


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    keys = ("pass1", "passk", "forget", "lost")
    sweep = {name: {k: [] for k in keys} for name, _ in BLOCKS}
    rl = {"pass1": [], "forget": [], "n": [], "base": []}
    curric = [[0.0, 0.0, 0.0] for _ in range(N_CHUNKS)]

    for world in WORLDS:
        task = toy_rl.make_task(seed=world)
        _, traces, rl_curve = toy_rl.run_rl(task, seed=1000 + world)
        rl["n"].append(len(traces))
        rl["base"].append(mean(rl_curve[0]))
        rl["pass1"].append(mean(rl_curve[-1]))
        rl["forget"].append(toy_rl.forgetting_stats(rl_curve)[0])
        shares = toy_rl.curriculum_shares(task, traces, N_CHUNKS)
        for c in range(N_CHUNKS):
            for j in range(3):
                curric[c][j] += shares[c][j] / len(WORLDS)
        for name, frac in BLOCKS:
            b = block_size(len(traces), frac)
            seeds = [0] if b == 1 else list(range(SHUFFLE_SEEDS))
            for s in seeds:
                order = toy_rl.order_traces(traces, b, seed=100 * world + s)
                curve = toy_rl.run_sft(task, order)
                forget, lost = toy_rl.forgetting_stats(curve)
                row = sweep[name]
                row["pass1"].append(mean(curve[-1]))
                row["passk"].append(toy_rl.mean_pass_at_k(curve[-1], K_LARGE))
                row["forget"].append(forget)
                row["lost"].append(lost)

    summ = {name: {k: mean(v) for k, v in sweep[name].items()} for name, _ in BLOCKS}

    # Plain text summary of the key numbers.
    print("Toy illustration on synthetic data (%d synthetic worlds, averages)." % len(WORLDS))
    print("Base model mean pass@1: %.3f" % mean(rl["base"]))
    print("Toy RL run: final mean pass@1 %.3f, forgetting events per prompt %.3f"
          % (mean(rl["pass1"]), mean(rl["forget"])))
    print("Successful traces with nonzero advantage, per run: %.0f" % mean(rl["n"]))
    print("SFT from the base model on those traces, shuffled inside blocks of size:")
    print("%-6s %8s %8s %14s %11s" % ("block", "pass@1", "pass@32", "forget/prompt", "lost share"))
    for name, _ in BLOCKS:
        r = summ[name]
        print("%-6s %8.3f %8.3f %14.3f %11.3f" % (name, r["pass1"], r["passk"], r["forget"], r["lost"]))
    print("Share of trace stream by base difficulty third (first tenth, last tenth):")
    for j, lab in enumerate(("hardest", "middle", "easiest")):
        print("  %-8s %.3f  ->  %.3f" % (lab, curric[0][j], curric[-1][j]))

    def r4(v):
        return round(float(v), 4)

    t, f = summ["1"], summ["all"]
    results = {
        "n_traces": round(mean(rl["n"]), 1),
        "base_pass1": r4(mean(rl["base"])),
        "rl_pass1": r4(mean(rl["pass1"])),
        "rl_forget_pp": r4(mean(rl["forget"])),
        "temporal_pass1": r4(t["pass1"]),
        "temporal_pass32": r4(t["passk"]),
        "temporal_forget_pp": r4(t["forget"]),
        "temporal_lost": r4(t["lost"]),
        "shuffled_pass1": r4(f["pass1"]),
        "shuffled_pass32": r4(f["passk"]),
        "shuffled_forget_pp": r4(f["forget"]),
        "shuffled_lost": r4(f["lost"]),
    }
    with open(os.path.join(OUT, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    chunks = list(range(1, N_CHUNKS + 1))
    idx = list(range(len(BLOCKS)))
    names = [name for name, _ in BLOCKS]
    panels = [
        {
            "title": "Where the training signal comes from",
            "xlabel": "tenth of the trace stream (RL order)",
            "ylabel": "share of traces",
            "xticks": ([1, 5, 10], ["1", "5", "10"]),
            "series": [
                ("hardest third at base", chunks, [curric[c][0] for c in range(N_CHUNKS)]),
                ("middle third at base", chunks, [curric[c][1] for c in range(N_CHUNKS)]),
                ("easiest third at base", chunks, [curric[c][2] for c in range(N_CHUNKS)]),
            ],
        },
        {
            "title": "Same traces, different order",
            "xlabel": "shuffle block size (traces)",
            "ylabel": "value after SFT",
            "xticks": (idx, names),
            "series": [
                ("final pass at 1", idx, [summ[n]["pass1"] for n in names]),
                ("pass at 32 (coverage)", idx, [summ[n]["passk"] for n in names]),
                ("share of learned prompts lost", idx, [summ[n]["lost"] for n in names]),
            ],
        },
    ]
    title = "Synthetic data toy. SFT on successful traces of a toy RL run, in different orders"
    backend = plotting.save_figure(os.path.join(OUT, "figure.png"), panels, title)
    print("Wrote results/results.json and results/figure.png (figure via %s)" % backend)
    print("Elapsed %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
