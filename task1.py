import numpy as np
import matplotlib.pyplot as plt
from market_env import (
    GRID, N_STATES, X0, X0_IDX, GAMMA, PORTFOLIO_NAMES,
    print_market_diagnostics, build_exact_mdp
)

ETA = 1e-8  # Stopping tolerance


def value_iteration(R, P, feasible_actions, eta=ETA):
    v = np.zeros(N_STATES)
    history_x0 = [v[X0_IDX]]
    k = 0

    while True:
        v_new = np.zeros(N_STATES)
        for s in range(N_STATES):
            q_vals = [R[s, a] + GAMMA * float(np.dot(P[s, a], v)) for a in feasible_actions[s]]
            v_new[s] = max(q_vals)
        k += 1
        history_x0.append(v_new[X0_IDX])
        if np.max(np.abs(v_new - v)) <= eta:
            v = v_new
            break
        v = v_new

    greedy_policy = np.zeros(N_STATES, dtype=int)
    for s in range(N_STATES):
        feas = feasible_actions[s]
        q_vals = [R[s, a] + GAMMA * float(np.dot(P[s, a], v)) for a in feas]
        greedy_policy[s] = feas[int(np.argmax(q_vals))]

    return v, greedy_policy, history_x0, k


def main():
    print_market_diagnostics()
    R, P, feasible_actions = build_exact_mdp()
    v_vi, pi_vi, history_x0, n_sweeps = value_iteration(R, P, feasible_actions, ETA)

    print("=== Task 1: Value Iteration Results ===")
    print(f"Tolerance eta          : {ETA}")
    print(f"Sweeps to converge     : {n_sweeps}")
    print(f"Final value v*(x0={X0:.0f})  : {v_vi[X0_IDX]:.8f}")
    print(f"Greedy portfolio at x0 : {PORTFOLIO_NAMES[pi_vi[X0_IDX]]}")
    print("Full greedy policy across wealth grid:")
    for s, x in enumerate(GRID):
        print(f"  x={x:4.1f} -> {PORTFOLIO_NAMES[pi_vi[s]]:14s} | v={v_vi[s]:.6f}")

    plt.figure(figsize=(6.5, 3.6))
    plt.plot(range(len(history_x0)), history_x0, color="#174778", linewidth=2.0)
    plt.xlabel("Sweep number $k$")
    plt.ylabel("$v_k(x_0)$")
    plt.title(f"Value Iteration Convergence at $x_0 = {X0:.0f}$")
    plt.tight_layout()
    plt.savefig("value_iteration.pdf")
    print("\nSaved figure to value_iteration.pdf")


if __name__ == "__main__":
    main()