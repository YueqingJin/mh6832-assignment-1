# MH6832 Assignment 1 — Portfolio Optimization in a Binomial Market

The three tasks use the same market model in `market_env.py`.

## Setup

Use Python 3.9.6. Clone or download this repository, open a terminal in the repository root, and install the dependencies:

```bash
python -m pip install numpy==2.0.2 matplotlib==3.9.4
```

Keep `market_env.py`, `task1.py`, `task2.py`, and `task3.py` in the same directory. Run each command below from the repository root. Each task runs independently and saves its figure in that directory.

## Task 1 — Value iteration

```bash
python task1.py
```

Runs value iteration from zero with a stopping tolerance of `1e-8`. It saves **Figure 1** as `value_iteration.pdf`. The run converges in 142 sweeps, with a value of `7.36507416` and greedy portfolio P3 at initial wealth 35.

## Task 2 — Policy iteration

```bash
python task2.py
```

Starts with P0 at every wealth level and alternates policy evaluation and improvement until the policy is stable. It saves **Figure 2** as `policy_iteration.pdf` and prints **Table 1** in the terminal. The final value at wealth 35 is `7.36507423`.

## Task 3 — First-visit Monte Carlo control

```bash
python task3.py
```

Compares exploring starts with ε-greedy control at ε = 0.05 and 0.20. Each run uses 15,000 training episodes and a fixed random seed. It saves **Figure 3** as `exploration_sensitivity.pdf` and prints **Table 2**, which summarizes exit outcomes from 5,000 fresh test episodes per evaluated policy.