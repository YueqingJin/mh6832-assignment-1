import random
import numpy as np
import matplotlib.pyplot as plt
from market_env import (
    N_STATES, N_ACTIONS, X0, X0_IDX, GAMMA, PORTFOLIO_NAMES,
    build_exact_mdp, evaluate_stochastic_policy, step_env
)
from task2 import policy_iteration

EPSILONS = [0.05, 0.20]
CHECKPOINTS = [500, 1000, 2000, 4000, 8000, 12000, 15000]
TOTAL_EPISODES = CHECKPOINTS[-1]
TEST_EPISODES = 5000

SEEDS = {
    "es": 101,
    "eps_0.05": 202,
    "eps_0.20": 303,
    "test_es": 404,
    "test_eps": 505,
}


def make_policy_matrix(greedy_pi, feasible_actions, eps=0.0):
    pi_probs = np.zeros((N_STATES, N_ACTIONS))
    for s in range(N_STATES):
        feas = feasible_actions[s]
        if eps == 0.0:
            pi_probs[s, greedy_pi[s]] = 1.0
        else:
            for a in feas:
                pi_probs[s, a] = eps / len(feas)
            pi_probs[s, greedy_pi[s]] += (1.0 - eps)
    return pi_probs


def train_mc_control(mode, R, P, feasible_actions, v_star_x0, seed, eps=0.0):
    rng = random.Random(seed)
    Q = np.zeros((N_STATES, N_ACTIONS))
    N_counts = np.zeros((N_STATES, N_ACTIONS), dtype=int)
    greedy_pi = [0] * N_STATES

    all_feasible_pairs = [(s, a) for s in range(N_STATES) for a in feasible_actions[s]]
    checkpoint_set = set(CHECKPOINTS)
    gaps = []
    x0_choices = {}

    for ep in range(1, TOTAL_EPISODES + 1):
        episode = []
        if mode == "es":
            s, a = rng.choice(all_feasible_pairs)
            rew, next_s, _ = step_env(s, a, rng)
            episode.append((s, a, rew))
            s = next_s
            while s is not None:
                a = greedy_pi[s]
                rew, next_s, _ = step_env(s, a, rng)
                episode.append((s, a, rew))
                s = next_s
        else:
            s = X0_IDX
            while s is not None:
                feas = feasible_actions[s]
                a = rng.choice(feas) if rng.random() < eps else greedy_pi[s]
                rew, next_s, _ = step_env(s, a, rng)
                episode.append((s, a, rew))
                s = next_s

        first_visit_idx = {}
        for t, (st, at, _) in enumerate(episode):
            if (st, at) not in first_visit_idx:
                first_visit_idx[(st, at)] = t

        G = 0.0
        visited_states = set()
        for t in range(len(episode) - 1, -1, -1):
            st, at, rt = episode[t]
            G = rt + GAMMA * G
            if first_visit_idx[(st, at)] == t:
                N_counts[st, at] += 1
                Q[st, at] += (G - Q[st, at]) / N_counts[st, at]
                visited_states.add(st)

        for st in visited_states:
            feas = feasible_actions[st]
            best_a = feas[0]
            best_q = Q[st, best_a]
            for a_cand in feas[1:]:
                if Q[st, a_cand] > best_q:
                    best_q = Q[st, a_cand]
                    best_a = a_cand
            greedy_pi[st] = best_a

        if ep in checkpoint_set:
            eval_eps = 0.0 if mode == "es" else eps
            pi_mat = make_policy_matrix(greedy_pi, feasible_actions, eps=eval_eps)
            v_eval = evaluate_stochastic_policy(pi_mat, R, P)
            gaps.append(v_star_x0 - v_eval[X0_IDX])
            x0_choices[ep] = PORTFOLIO_NAMES[greedy_pi[X0_IDX]]

    return greedy_pi, gaps, x0_choices


def test_policy(greedy_pi, feasible_actions, n_episodes, seed, eps=0.0):
    rng = random.Random(seed)
    low_count = 0
    high_count = 0
    total_weeks = 0

    for _ in range(n_episodes):
        s = X0_IDX
        weeks = 0
        while s is not None:
            feas = feasible_actions[s]
            a = rng.choice(feas) if (eps > 0.0 and rng.random() < eps) else greedy_pi[s]
            _, next_s, exit_type = step_env(s, a, rng)
            weeks += 1
            if exit_type == "Low":
                low_count += 1
            elif exit_type == "High":
                high_count += 1
            s = next_s
        total_weeks += weeks

    return low_count / n_episodes, high_count / n_episodes, total_weeks / n_episodes


def main():
    R, P, feasible_actions = build_exact_mdp()
    v_star, _, _, _ = policy_iteration(R, P, feasible_actions)
    v_star_x0 = float(v_star[X0_IDX])
    print(f"Benchmark v*(x0={X0:.0f}) from Policy Iteration: {v_star_x0:.8f}")

    print("Running Exploring Starts...")
    pi_es, gaps_es, choices_es = train_mc_control(
        "es", R, P, feasible_actions, v_star_x0, seed=SEEDS["es"], eps=0.0
    )
    print(f"Running eps-greedy (eps={EPSILONS[0]})...")
    pi_e1, gaps_e1, choices_e1 = train_mc_control(
        "eps_greedy", R, P, feasible_actions, v_star_x0, seed=SEEDS["eps_0.05"], eps=EPSILONS[0]
    )
    print(f"Running eps-greedy (eps={EPSILONS[1]})...")
    pi_e2, gaps_e2, choices_e2 = train_mc_control(
        "eps_greedy", R, P, feasible_actions, v_star_x0, seed=SEEDS["eps_0.20"], eps=EPSILONS[1]
    )

    first_cp, last_cp = CHECKPOINTS[0], CHECKPOINTS[-1]
    print("\n=== Figure 3: Optimality Gaps and g_n(x0) at First & Last Checkpoints ===")
    print(f"Checkpoints: {CHECKPOINTS}")
    print(f"ES         | First ({first_cp}): g(x0)={choices_es[first_cp]:14s}, gap={gaps_es[0]:.6f} | "
          f"Last ({last_cp}): g(x0)={choices_es[last_cp]:14s}, gap={gaps_es[-1]:.6f}")
    print(f"eps={EPSILONS[0]:.2f}   | First ({first_cp}): g(x0)={choices_e1[first_cp]:14s}, gap={gaps_e1[0]:.6f} | "
          f"Last ({last_cp}): g(x0)={choices_e1[last_cp]:14s}, gap={gaps_e1[-1]:.6f}")
    print(f"eps={EPSILONS[1]:.2f}   | First ({first_cp}): g(x0)={choices_e2[first_cp]:14s}, gap={gaps_e2[0]:.6f} | "
          f"Last ({last_cp}): g(x0)={choices_e2[last_cp]:14s}, gap={gaps_e2[-1]:.6f}")

    plt.figure(figsize=(6.8, 3.8))
    plt.plot(CHECKPOINTS, gaps_es, marker="o", label="Exploring Starts (greedy eval)", linewidth=2.0)
    plt.plot(CHECKPOINTS, gaps_e1, marker="s", label=f"$\\varepsilon$-greedy ($\\varepsilon={EPSILONS[0]}$)", linewidth=2.0)
    plt.plot(CHECKPOINTS, gaps_e2, marker="^", label=f"$\\varepsilon$-greedy ($\\varepsilon={EPSILONS[1]}$)", linewidth=2.0)
    plt.xlabel("Training episodes $n$")
    plt.ylabel("Optimality gap $v^*(x_0) - v_{\\pi_n}(x_0)$")
    plt.title(f"First-Visit Monte Carlo Control: Optimality Gap at $x_0 = {X0:.0f}$")
    plt.legend()
    plt.tight_layout()
    plt.savefig("exploration_sensitivity.pdf")
    print("\nSaved figure to exploration_sensitivity.pdf")

    low_es, high_es, tau_es = test_policy(pi_es, feasible_actions, TEST_EPISODES, SEEDS["test_es"], eps=0.0)
    low_e1, high_e1, tau_e1 = test_policy(pi_e1, feasible_actions, TEST_EPISODES, SEEDS["test_eps"], eps=EPSILONS[0])

    print(f"\n=== Table 2: Exit Outcomes from x0 = {X0:.0f} (N = {TEST_EPISODES} fresh episodes) ===")
    print(f"{'Policy':32s} | {'Frac Y_tau < L':>14s} | {'Frac Y_tau >= H':>15s} | {'Mean tau (wks)':>14s}")
    print("-" * 85)
    print(f"{'Greedy after exploring starts':32s} | {low_es:14.4f} | {high_es:15.4f} | {tau_es:14.2f}")
    print(f"{f'eps-greedy (eps={EPSILONS[0]})':32s} | {low_e1:14.4f} | {high_e1:15.4f} | {tau_e1:14.2f}")


if __name__ == "__main__":
    main()