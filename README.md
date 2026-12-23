# How Trace Order Shapes Forgetting in a Toy RL Loop

A pure Python toy that fine tunes a small softmax policy on the successful traces of its own toy RL run, sweeps how much of their original temporal order is kept, and measures forgetting events, pass@1 and pass@32.

Inspired by Shen et al., Endogenous Forgetting in RL Post-Training (arXiv:2611.35529). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/trace-order-forgetting-toy-5529/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Successful traces per run (average over worlds) | 10157.7 |
| Base model mean pass@1 (fraction) | 0.2462 |
| Toy RL run final mean pass@1 (fraction) | 0.6561 |
| Toy RL run forgetting events per prompt | 0.0694 |
| Exact order fine tuning: final pass@1 (fraction) | 0.605 |
| Exact order fine tuning: pass@32 (fraction) | 0.856 |
| Exact order fine tuning: forgetting events per prompt | 0.0625 |
| Exact order: share of learned prompts lost | 0.0668 |
| Fully shuffled fine tuning: final pass@1 (fraction) | 0.5721 |
| Fully shuffled fine tuning: pass@32 (fraction) | 0.8861 |
| Fully shuffled: forgetting events per prompt | 0.0174 |
| Fully shuffled: share of learned prompts lost | 0.0328 |

- In this toy run, the source of the successful traces shifted over the stream. The hardest third of prompts went from 0.114 of the traces in the first tenth to 0.309 in the last tenth, while the easiest third fell from 0.568 to 0.369.
- Fine tuning on the traces in their exact order (block size 1) gave 0.062 forgetting events per prompt and a lost share of 0.067. Fully shuffling the same traces gave 0.017 and 0.033.
- Forgetting went down steadily as the shuffle blocks grew, from 0.062 at block size 1 to 0.042 at 1/16 and 0.028 at 1/4.
- Shuffling did not help on every measure. Final pass@1 was 0.605 with exact order and 0.572 when fully shuffled, while pass@32 went from 0.856 to 0.886.
- For context, the toy RL run itself raised mean pass@1 from 0.246 at the base model to 0.656, with 0.069 forgetting events per prompt.

## Limits

- Everything here is a toy illustration on synthetic data the code generates: 3 small synthetic worlds with 48 prompts each and a linear softmax policy over 8 answers. It is not the paper's data or models.
- The numbers are averages over only 3 synthetic worlds, so small differences between block sizes (for example 0.605 versus 0.604 pass@1) may just be noise.
- This is not a test of the paper's method and does not reproduce, confirm or refute any of its results. It only shows what this one small simulation printed.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
