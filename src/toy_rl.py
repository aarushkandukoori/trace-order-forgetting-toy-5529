"""Toy illustration on synthetic data (no language model, no real tasks).

The "policy" is a linear softmax over K discrete answers. Each synthetic prompt
has a fixed unit feature vector and a small set of correct answers. All prompts
share one weight matrix, so pushing some prompts toward their answers can pull
other prompts away from theirs. That shared capacity is what makes forgetting
possible in this toy.

Inspired by Shen et al., Endogenous Forgetting in RL Post-Training
(arXiv:2611.35529). Every size, threshold, learning rate and schedule below is
this toy's own choice. Pure standard library on purpose, so it runs on any
Python 3 with no installs.
"""

import math
import random


def make_task(seed, n_prompts=48, dim=6, n_actions=8, n_correct=2, init_scale=1.5):
    """Build synthetic prompts, their correct answer sets and a random base model."""
    rng = random.Random(seed)
    xs = []
    for _ in range(n_prompts):
        v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        norm = math.sqrt(sum(t * t for t in v))
        xs.append([t / norm for t in v])
    correct = [set(rng.sample(range(n_actions), n_correct)) for _ in range(n_prompts)]
    w0 = [[rng.gauss(0.0, init_scale) for _ in range(dim)] for _ in range(n_actions)]
    return {"xs": xs, "correct": correct, "w0": w0, "K": n_actions, "d": dim}


def copy_w(w):
    """Deep copy of a weight matrix stored as a list of rows."""
    return [row[:] for row in w]


def zeros(task):
    """A zero gradient buffer with the shape of the weights."""
    return [[0.0] * task["d"] for _ in range(task["K"])]


def probs(w, x):
    """Softmax answer probabilities of policy w on prompt features x."""
    z = [sum(wk * xj for wk, xj in zip(row, x)) for row in w]
    m = max(z)
    e = [math.exp(t - m) for t in z]
    s = sum(e)
    return [t / s for t in e]


def success_probs(w, task):
    """Exact pass@1 per prompt (probability mass on that prompt's correct answers)."""
    out = []
    for x, good in zip(task["xs"], task["correct"]):
        p = probs(w, x)
        out.append(sum(p[a] for a in good))
    return out


def mean_pass_at_k(snapshot, k):
    """Exact mean pass@k from per prompt pass@1 values (independent samples)."""
    return sum(1.0 - (1.0 - p) ** k for p in snapshot) / len(snapshot)


def sample(p, rng):
    """Draw one answer index from probabilities p."""
    u = rng.random()
    acc = 0.0
    for k, pk in enumerate(p):
        acc += pk
        if u < acc:
            return k
    return len(p) - 1


def add_grad(g, x, p, a, coef):
    """g += coef * gradient of log pi(a | x). Row k gets (1[k = a] - p_k) * x."""
    for k, row in enumerate(g):
        c = coef * ((1.0 if k == a else 0.0) - p[k])
        for j, xj in enumerate(x):
            row[j] += c * xj


def apply_update(w, g, lr):
    """Gradient ascent step w += lr * g, in place."""
    for wrow, grow in zip(w, g):
        for j, gj in enumerate(grow):
            wrow[j] += lr * gj


def run_rl(task, seed, steps=500, batch=8, group=8, lr=0.5, eval_every=10):
    """Toy on-policy RL with a group mean baseline on a FIXED prompt set.

    Prompts are drawn uniformly at every step. A group where all samples agree
    (all right or all wrong) has zero advantage and gives no update. Kept traces
    are the successful samples from groups with nonzero advantage, meaning the
    successes that actually carried a training signal (a choice made for this toy).
    Returns final weights, traces as (step, prompt, answer), and pass@1 snapshots.
    """
    rng = random.Random(seed)
    w = copy_w(task["w0"])
    n_prompts = len(task["xs"])
    traces = []
    curve = [success_probs(w, task)]
    for t in range(steps):
        g = zeros(task)
        for _ in range(batch):
            i = rng.randrange(n_prompts)
            x, good = task["xs"][i], task["correct"][i]
            p = probs(w, x)
            acts = [sample(p, rng) for _ in range(group)]
            rewards = [1.0 if a in good else 0.0 for a in acts]
            mean_r = sum(rewards) / group
            if mean_r in (0.0, 1.0):
                continue  # zero advantage, so no signal and no kept trace
            for a, r in zip(acts, rewards):
                add_grad(g, x, p, a, (r - mean_r) / group)
                if r == 1.0:
                    traces.append((t, i, a))
        apply_update(w, g, lr)
        if (t + 1) % eval_every == 0:
            curve.append(success_probs(w, task))
    return w, traces, curve


def order_traces(traces, block, seed):
    """Shuffle the trace stream only inside consecutive blocks of the given size.

    block = 1 keeps the exact temporal order. block >= len(traces) is a full shuffle.
    """
    rng = random.Random(seed)
    out = []
    for start in range(0, len(traces), block):
        chunk = list(traces[start:start + block])
        rng.shuffle(chunk)
        out.extend(chunk)
    return out


def run_sft(task, ordered, batch=16, lr=0.5, n_evals=50):
    """One pass of supervised fine tuning from the base model on ordered traces.

    Each step is a mean cross entropy gradient over a minibatch of consecutive
    traces. Returns pass@1 snapshots (about n_evals of them, plus the start).
    """
    w = copy_w(task["w0"])
    n_steps = math.ceil(len(ordered) / batch)
    every = max(1, n_steps // n_evals)
    curve = [success_probs(w, task)]
    for s in range(n_steps):
        chunk = ordered[s * batch:(s + 1) * batch]
        g = zeros(task)
        for _, i, a in chunk:
            x = task["xs"][i]
            add_grad(g, x, probs(w, x), a, 1.0 / len(chunk))
        apply_update(w, g, lr)
        if (s + 1) % every == 0 or s == n_steps - 1:
            curve.append(success_probs(w, task))
    return curve


def forgetting_stats(curve, hi=0.6, lo=0.4):
    """Count learned then lost transitions per prompt, with hysteresis.

    A prompt counts as learned once pass@1 >= hi (the base model counts too) and
    as forgotten when it later drops below lo. Returns (forgetting events per
    prompt, share of ever learned prompts that are forgotten at the end).
    """
    n_prompts = len(curve[0])
    events, ever, lost = 0, 0, 0
    for i in range(n_prompts):
        state = curve[0][i] >= hi
        hit = state
        for snap in curve[1:]:
            if state and snap[i] < lo:
                state = False
                events += 1
            elif (not state) and snap[i] >= hi:
                state = True
                hit = True
        if hit:
            ever += 1
            if not state:
                lost += 1
    return events / n_prompts, lost / max(1, ever)


def curriculum_shares(task, traces, n_chunks):
    """Share of traces in each tenth of the stream from each base difficulty third.

    Prompts are split into thirds by base model pass@1. Index 0 is the hardest
    third, index 2 the easiest. This shows which prompts feed the signal over time.
    """
    base = success_probs(task["w0"], task)
    ranked = sorted(range(len(base)), key=lambda i: base[i])
    third = [0] * len(base)
    for rank, i in enumerate(ranked):
        third[i] = min(2, 3 * rank // len(base))
    n = len(traces)
    shares = []
    for c in range(n_chunks):
        chunk = traces[c * n // n_chunks:(c + 1) * n // n_chunks]
        counts = [0, 0, 0]
        for _, i, _ in chunk:
            counts[third[i]] += 1
        total = max(1, len(chunk))
        shares.append([v / total for v in counts])
    return shares
