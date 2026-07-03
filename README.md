# The Learning Trap: Simulations

Toy simulations accompanying *The Learning Trap: What Simulated Clueless Agents
Reveal About the Unawareness Argument*, a submission to the EA Forum's
Cluelessness Critiques Competition (2026).

## Contents

- `sims.py` — all three models, self-contained:
  - **Model 1**: feedback-rich bandit comparing a precise Bayesian (Thompson
    sampling) against two imprecise agents with identical credal sets that
    differ only in how they respond to incomparability (status-quo default vs.
    free picking among the maximal set).
  - **Model 2**: feedback-free one-shot choice, where precisified "best
    guesses" perform identically to a coin flip.
  - **Model 3**: action-triggered awareness growth — explore-then-adapt
    policies vs. permanent abstention, with the break-even threshold as a
    function of horizon.
- `figures/` — the two figures used in the essay.

## Reproducing

```bash
pip install -r requirements.txt
python sims.py
```

Runs in about a minute on a laptop. All randomness is seeded; the printed
summary statistics and saved figures should reproduce exactly.

## License

MIT
