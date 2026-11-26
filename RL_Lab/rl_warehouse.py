"""
CS-407 AI Laboratory - Reinforcement Learning and Deep RL
Tabular Q-learning, DQN, and two-robot collision avoidance in a warehouse grid.

Student : Pranay Ghumatkar
Roll No : 2024A3PS0328G

This program implements:
  Part I:   Tabular Q-learning for a single robot navigating a 5x5 grid
  Part II:  Deep Q-Network (DQN) replacing the Q-table
  Part III: Two-robot controller with collision detection

Requires: numpy, matplotlib, torch (CPU is sufficient)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import deque
from collections.abc import Callable

# ----------------------------------------------------------------------
# Try to import torch; if unavailable, mark DQN as unavailable
# ----------------------------------------------------------------------
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# ======================================================================
# Environment: single-robot warehouse (5x5 grid)
# ======================================================================

GRID_SIZE = 5
OBSTACLES = {(0, 2), (1, 2), (3, 2), (4, 2)}
START = (2, 0)
GOAL = (2, 4)
MAX_STEPS = 40
GAMMA = 0.95

# Action codes: 0=Up, 1=Down, 2=Left, 3=Right, 4=Wait
ACTION_DELTAS = {
    0: (-1, 0),   # Up
    1: (1, 0),    # Down
    2: (0, -1),   # Left
    3: (0, 1),    # Right
    4: (0, 0),    # Wait
}
ACTION_NAMES = {0: "Up", 1: "Down", 2: "Left", 3: "Right", 4: "Wait"}
NUM_ACTIONS = 5


class WarehouseEnv:
    """Single-robot warehouse environment.

    Deterministic grid world with obstacles.  Reaching the goal terminates;
    the 40-step cutoff truncates.
    """

    def __init__(self, start=START, goal=GOAL):
        self.start = start
        self.goal = goal
        self.position = start
        self.steps = 0
        self._terminated = False

    # -- helpers ----------------------------------------------------------

    @staticmethod
    def _in_bounds(r, c):
        return 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE

    @staticmethod
    def _is_free(r, c):
        return WarehouseEnv._in_bounds(r, c) and (r, c) not in OBSTACLES

    # -- reset / step ----------------------------------------------------

    def reset(self):
        self.position = self.start
        self.steps = 0
        self._terminated = False
        return self.position

    def step(self, action):
        """Execute one action. Returns (next_pos, reward, terminated, truncated, info)."""
        self.steps += 1
        dr, dc = ACTION_DELTAS[action]
        nr, nc = self.position[0] + dr, self.position[1] + dc

        if not self._is_free(nr, nc):
            # Obstacle or boundary: stay in place, penalty
            reward = -1.0
            next_pos = self.position
            terminated = False
        elif (nr, nc) == self.goal:
            reward = 10.0
            next_pos = (nr, nc)
            terminated = True
        else:
            reward = -0.1
            next_pos = (nr, nc)
            terminated = False

        self.position = next_pos
        truncated = (self.steps >= MAX_STEPS) and not terminated
        info = {"invalid": reward == -1.0}
        return next_pos, reward, terminated, truncated, info

    # -- rendering -------------------------------------------------------

    def render_grid(self, path=None):
        path = set(path or [])
        lines = []
        for r in range(GRID_SIZE):
            row = ""
            for c in range(GRID_SIZE):
                if (r, c) in OBSTACLES:
                    row += "#"
                elif (r, c) == self.goal:
                    row += "G" if (r, c) not in path else "*"
                elif (r, c) == self.start:
                    row += "S" if (r, c) not in path else "*"
                elif (r, c) in path:
                    row += "*"
                else:
                    row += "."
            lines.append(row)
        return "\n".join(lines)


# ======================================================================
# Tabular Q-learning
# ======================================================================

def make_q_table():
    """25 cells x 5 actions, initialised to zero."""
    return np.zeros((GRID_SIZE * GRID_SIZE, NUM_ACTIONS))


def state_index(pos):
    """Map (r,c) to a linear index 5*r + c."""
    return pos[0] * GRID_SIZE + pos[1]


def epsilon_greedy(q_table, state_idx, epsilon, rng):
    """Epsilon-greedy action selection. Ties broken randomly."""
    if rng.random() < epsilon:
        return rng.integers(NUM_ACTIONS)
    q_vals = q_table[state_idx]
    max_q = q_vals.max()
    best = np.where(q_vals == max_q)[0]
    return rng.choice(best)


def q_learning_update(q_table, s_idx, a, r, next_s_idx, terminated, truncated, alpha, gamma):
    """One Q-learning update. Returns the TD target and the TD error."""
    if terminated:
        target = r
    else:
        # truncated: bootstrap from next state (do not zero out)
        target = r + gamma * q_table[next_s_idx].max()
    td_error = target - q_table[s_idx, a]
    q_table[s_idx, a] += alpha * td_error
    return target, td_error


def train_q_learning(
    env,
    q_table,
    episodes=1500,
    epsilon_start=1.0,
    epsilon_end=0.05,
    epsilon_decay_episodes=1200,
    alpha=0.2,
    gamma=GAMMA,
    seed=7,
):
    """Train with tabular Q-learning. Returns training history."""
    rng = np.random.default_rng(seed)
    epsilon_decay = (epsilon_start - epsilon_end) / epsilon_decay_episodes

    history = {
        "episode_return": [],
        "episode_success": [],
        "epsilon": [],
        "invalid_moves": [],
    }

    for ep in range(episodes):
        epsilon = max(epsilon_end, epsilon_start - epsilon_decay * ep)
        s = env.reset()
        ep_return = 0.0
        ep_invalid = 0
        reached_goal = False

        for _ in range(MAX_STEPS):
            s_idx = state_index(s)
            a = epsilon_greedy(q_table, s_idx, epsilon, rng)
            next_s, r, terminated, truncated, info = env.step(a)
            next_s_idx = state_index(next_s)

            q_learning_update(
                q_table, s_idx, a, r, next_s_idx,
                terminated, truncated, alpha, gamma
            )

            ep_return += r
            if info["invalid"]:
                ep_invalid += 1
            if terminated:
                reached_goal = True
                break
            s = next_s

        history["episode_return"].append(ep_return)
        history["episode_success"].append(reached_goal)
        history["epsilon"].append(epsilon)
        history["invalid_moves"].append(ep_invalid)

    return history


def greedy_trajectory(env, q_table, start=None):
    """Evaluate the greedy policy from `start`. Returns list of positions."""
    if start is not None:
        env.start = start
    s = env.reset()
    path = [s]
    for _ in range(MAX_STEPS):
        s_idx = state_index(s)
        q_vals = q_table[s_idx]
        max_q = q_vals.max()
        best = np.where(q_vals == max_q)[0]
        a = best[0]  # deterministic tie-breaking: first max
        next_s, r, terminated, truncated, info = env.step(a)
        path.append(next_s)
        if terminated:
            break
        s = next_s
    return path


def random_policy_eval(env, episodes=100, seed=7):
    """Evaluate a uniformly random policy for comparison."""
    rng = np.random.default_rng(seed)
    results = {
        "successes": 0,
        "timeouts": 0,
        "steps_to_goal": [],
        "invalid_moves": [],
    }
    for _ in range(episodes):
        s = env.reset()
        ep_invalid = 0
        for step in range(MAX_STEPS):
            a = rng.integers(NUM_ACTIONS)
            next_s, r, terminated, truncated, info = env.step(a)
            if info["invalid"]:
                ep_invalid += 1
            if terminated:
                results["successes"] += 1
                results["steps_to_goal"].append(step + 1)
                results["invalid_moves"].append(ep_invalid)
                break
            s = next_s
        else:
            results["timeouts"] += 1
            results["invalid_moves"].append(ep_invalid)
    return results


# ======================================================================
# DQN (Deep Q-Network)
# ======================================================================

if TORCH_AVAILABLE:

    class DQN(nn.Module):
        """One-hot input (25) -> 64 ReLU -> 64 ReLU -> 5 linear outputs (Q-values)."""

        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(25, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.ReLU(),
                nn.Linear(64, NUM_ACTIONS),
            )

        def forward(self, x):
            return self.net(x)


    class ReplayBuffer:
        """Experience replay buffer storing (state_onehot, action, reward, next_state_onehot, done)."""

        def __init__(self, capacity=20000):
            self.buffer = deque(maxlen=capacity)

        def push(self, state_oh, action, reward, next_state_oh, done):
            self.buffer.append((state_oh, action, reward, next_state_oh, done))

        def sample(self, batch_size):
            batch = random.sample(self.buffer, batch_size)
            states = torch.stack([b[0] for b in batch])
            actions = torch.tensor([b[1] for b in batch], dtype=torch.long)
            rewards = torch.tensor([b[2] for b in batch], dtype=torch.float32)
            next_states = torch.stack([b[3] for b in batch])
            dones = torch.tensor([b[4] for b in batch], dtype=torch.float32)
            return states, actions, rewards, next_states, dones

        def __len__(self):
            return len(self.buffer)


    import random  # needed for ReplayBuffer.sample (used above)


    def state_to_onehot(pos):
        idx = state_index(pos)
        oh = torch.zeros(25)
        oh[idx] = 1.0
        return oh


    def train_dqn(
        env,
        episodes=12000,          # environment steps
        batch_size=64,
        buffer_capacity=20000,
        lr=0.001,
        gamma=GAMMA,
        sync_every=250,
        learn_every=4,
        warmup_steps=500,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay_fraction=0.8,
        seed=7,
    ):
        """Train a DQN on the single-robot warehouse. Returns history and networks."""
        rng = np.random.default_rng(seed)
        device = torch.device("cpu")

        online_net = DQN().to(device)
        target_net = DQN().to(device)
        target_net.load_state_dict(online_net.state_dict())
        target_net.eval()

        optimizer = optim.Adam(online_net.parameters(), lr=lr)
        replay = ReplayBuffer(buffer_capacity)

        epsilon_decay = (epsilon_start - epsilon_end) / (episodes * epsilon_decay_fraction)
        epsilon = epsilon_start

        history = {
            "step_return": [],
            "step_success": [],
            "epsilon": [],
        }

        s = env.reset()
        total_steps = 0
        episode_return = 0.0
        episode_success = False
        episode_steps = 0

        while total_steps < episodes:
            s_idx = state_index(s)
            s_oh = state_to_onehot(s).to(device)

            # epsilon-greedy action
            if rng.random() < epsilon:
                a = rng.integers(NUM_ACTIONS)
            else:
                with torch.no_grad():
                    q_vals = online_net(s_oh.unsqueeze(0)).squeeze(0)
                max_q = q_vals.max().item()
                best = (q_vals == max_q).nonzero(as_tuple=True)[0].tolist()
                a = rng.choice(best) if len(best) > 1 else best[0]

            next_s, r, terminated, truncated, info = env.step(a)
            next_s_oh = state_to_onehot(next_s).to(device)
            done = float(terminated)  # 1.0 if true termination, else 0.0

            replay.push(s_oh, a, r, next_s_oh, done)

            episode_return += r
            episode_steps += 1
            if terminated:
                episode_success = True
                next_s = env.reset()
            elif truncated:
                next_s = env.reset()
            else:
                s = next_s

            total_steps += 1

            # Learning
            if total_steps >= warmup_steps and total_steps % learn_every == 0:
                states, actions, rewards, next_states, dones = replay.sample(batch_size)
                states, actions, rewards, next_states, dones = (
                    states.to(device), actions.to(device), rewards.to(device),
                    next_states.to(device), dones.to(device),
                )

                # TD target: reward + gamma * max Q_target(next) for non-terminal
                with torch.no_grad():
                    next_q = target_net(next_states).max(dim=1).values
                    targets = rewards + gamma * next_q * (1 - dones)

                # Current Q for the taken action
                current_q = online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
                loss = nn.MSELoss()(current_q, targets)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                # Sync target network
                if total_steps % (sync_every * learn_every) == 0:
                    target_net.load_state_dict(online_net.state_dict())

            # Record per-step
            history["step_return"].append(episode_return)
            history["step_success"].append(episode_success)
            history["epsilon"].append(epsilon)

            # Decay epsilon
            if total_steps < episodes * epsilon_decay_fraction:
                epsilon = max(epsilon_end, epsilon - epsilon_decay)

        return history, online_net, target_net

    def greedy_dqn_trajectory(env, online_net, start=None):
        """Greedy trajectory using DQN. Returns list of positions."""
        if start is not None:
            env.start = start
        s = env.reset()
        path = [s]
        device = next(online_net.parameters()).device
        for _ in range(MAX_STEPS):
            s_oh = state_to_onehot(s).to(device)
            with torch.no_grad():
                q_vals = online_net(s_oh.unsqueeze(0)).squeeze(0)
            max_q = q_vals.max().item()
            best = (q_vals == max_q).nonzero(as_tuple=True)[0].tolist()
            a = best[0]
            next_s, r, terminated, truncated, info = env.step(a)
            path.append(next_s)
            if terminated:
                break
            s = next_s
        return path


# ======================================================================
# Two-robot environment
# ======================================================================

def two_robot_state_index(pA, pB):
    """Joint state index: 25 * idxA + idxB, total 625 states."""
    return 25 * state_index(pA) + state_index(pB)


def two_robot_state_from_index(idx):
    idxA, idxB = divmod(idx, 25)
    return divmod(idxA, GRID_SIZE), divmod(idxB, GRID_SIZE)


def apply_single_robot_action(pos, action, at_goal):
    """Return (new_pos, invalid). A robot at its goal stays regardless of action."""
    if at_goal:
        return pos, False
    dr, dc = ACTION_DELTAS[action]
    nr, nc = pos[0] + dr, pos[1] + dc
    if not WarehouseEnv._is_free(nr, nc):
        return pos, True
    return (nr, nc), False


def check_collision(pA_old, pB_old, pA_new, pB_new):
    """Return True if a collision occurred."""
    # Same-cell collision
    if pA_new == pB_new:
        return True
    # Swap collision
    if pA_new == pB_old and pB_new == pA_old:
        return True
    return False


def two_robot_step(pA, pB, goalA, goalB, aA, aB):
    """Execute one joint step. Returns (newA, newB, reward, collision, terminated, info)."""
    atA = (pA == goalA)
    atB = (pB == goalB)

    # Proposed moves
    propA, invA = apply_single_robot_action(pA, aA, atA)
    propB, invB = apply_single_robot_action(pB, aB, atB)

    # Collision check
    collision = check_collision(pA, pB, propA, propB)

    if collision:
        # Collision overrides everything; positions unchanged for reporting
        reward = -10.0
        terminated = True
        info = {"collision": True, "invalidA": invA, "invalidB": invB}
        return pA, pB, reward, True, terminated, info

    # Count invalid moves (robots not at goal only)
    b = (1 if invA else 0) + (1 if invB else 0)

    # Count newly reached goals
    newlyA = (not atA) and (propA == goalA)
    newlyB = (not atB) and (propB == goalB)
    k = (1 if newlyA else 0) + (1 if newlyB else 0)

    both_at_goals = (propA == goalA) and (propB == goalB)
    I = 1 if both_at_goals else 0

    reward = -0.1 * b + 5 * k + 5 * I
    terminated = both_at_goals

    info = {"collision": False, "invalidA": invA, "invalidB": invB,
            "newlyA": newlyA, "newlyB": newlyB}
    return propA, propB, reward, False, terminated, info


def two_robot_greedy_trajectory(online_net, startA=START, startB=GOAL, max_steps=40):
    """Greedy two-robot trajectory. Returns list of (posA, posB) tuples."""
    sA, sB = startA, startB
    path = [(sA, sB)]
    device = next(online_net.parameters()).device

    for _ in range(max_steps):
        sA_idx = state_index(sA)
        sB_idx = state_index(sB)
        sA_oh = torch.zeros(25)
        sA_oh[sA_idx] = 1.0
        sB_oh = torch.zeros(25)
        sB_oh[sB_idx] = 1.0
        joint_oh = torch.cat([sA_oh, sB_oh]).to(device)

        with torch.no_grad():
            q_vals = online_net(joint_oh.unsqueeze(0)).squeeze(0)
        max_q = q_vals.max().item()
        best = (q_vals == max_q).nonzero(as_tuple=True)[0].tolist()
        j = best[0]  # deterministic tie-breaking

        aA, aB = divmod(j, 5)

        atA = (sA == GOAL)  # Robot A's goal is (2,4) normally; in two-robot A starts left
        atB = (sB == START)  # Robot B's goal is (2,0)

        propA, invA = apply_single_robot_action(sA, aA, sA == GOAL)
        propB, invB = apply_single_robot_action(sB, aB, sB == START)

        collision = check_collision(sA, sB, propA, propB)
        if collision:
            path.append((sA, sB))  # positions unchanged
            break

        sA, sB = propA, propB
        path.append((sA, sB))

        if sA == GOAL and sB == START:
            break

    return path


# ======================================================================
# Plotting
# ======================================================================

def plot_training_history(history, title, ylabel, filename):
    """Plot a metric with a 50-episode moving average."""
    window = 50
    data = np.array(history)
    if len(data) == 0:
        return
    cumsum = np.cumsum(np.insert(data, 0, 0))
    ma = (cumsum[window:] - cumsum[:-window]) / window

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(data, alpha=0.3, label="raw")
    ax.plot(range(window - 1, len(data)), ma, linewidth=2, label=f"{window}-episode MA")
    ax.set_xlabel("Episode")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)


# ======================================================================
# Main
# ======================================================================

def main():
    print("=" * 70)
    print("RL LAB - Q-learning, DQN, and two-robot collision avoidance")
    print("Pranay Ghumatkar  |  2024A3PS0328G")
    print("=" * 70)

    # -----------------------------------------------------------------
    # Part I: Tabular Q-learning
    # -----------------------------------------------------------------
    print("\n" + "=" * 50)
    print("PART I — Tabular Q-learning (single robot)")
    print("=" * 50)

    env = WarehouseEnv()
    q_table = make_q_table()

    print("\n--- Environment specification ---")
    print(f"    grid {GRID_SIZE}x{GRID_SIZE}")
    print(f"    obstacles : {sorted(OBSTACLES)}")
    print(f"    start      : {START}")
    print(f"    goal       : {GOAL}")
    print(f"    actions    : {NUM_ACTIONS} (Up, Down, Left, Right, Wait)")
    print(f"    gamma      : {GAMMA}")
    print(f"    max steps  : {MAX_STEPS}")

    print("\n--- Environment tests ---")
    test_cases = [
        ((0, 0), 0, (0, 0), -1.0, False),    # Up at corner -> stay, -1
        ((1, 1), 3, (1, 1), -1.0, False),    # Right into obstacle -> stay, -1
        ((2, 1), 3, (2, 2), -0.1, False),    # Right into free cell
        ((2, 1), 4, (2, 1), -0.1, False),    # Wait
        ((2, 3), 3, (2, 4), 10.0, True),     # Right to goal
    ]
    for pos, action, exp_pos, exp_r, exp_term in test_cases:
        e = WarehouseEnv()
        e.position = pos
        next_pos, r, term, trunc, info = e.step(action)
        ok = (next_pos == exp_pos and r == exp_r and term == exp_term)
        print(f"    ({pos[0]},{pos[1]}) {ACTION_NAMES[action]:5} -> "
              f"({next_pos[0]},{next_pos[1]}), r={r}, term={term}  "
              f"{'[OK]' if ok else '[FAIL]'}")

    print("\n--- Q-learning update tests ---")
    # Test 1: non-terminal
    q = np.zeros((25, 5))
    q[0, 0] = 0.4
    target, td = q_learning_update(q, 0, 0, 1.0, 0, False, False, 0.2, 0.95)
    # target = 1 + 0.95 * max Q(s') = 1 + 0.95*2 = 2.9 (if max Q=2)
    # Use a custom setup: set next state max to 2
    q[0, 0] = 0.4
    q[1, :] = 0
    q[1, 2] = 2.0  # max Q(s') = 2
    target, td = q_learning_update(q, 0, 0, 1.0, 1, False, False, 0.2, 0.95)
    expected_target = 1.0 + 0.95 * 2.0
    print(f"    Non-terminal: target={target:.4f} (expected {expected_target:.4f}), "
          f"Q(0,0)={q[0,0]:.4f}  {'[OK]' if abs(target - expected_target) < 1e-6 else '[FAIL]'}")

    # Test 2: terminal
    q[0, 0] = 0.4
    target, td = q_learning_update(q, 0, 0, 5.0, 0, True, False, 0.2, 0.95)
    expected_target = 5.0
    print(f"    Terminal:     target={target:.4f} (expected {expected_target:.4f}), "
          f"Q(0,0)={q[0,0]:.4f}  {'[OK]' if abs(target - expected_target) < 1e-6 else '[FAIL]'}")

    # Test 3: truncated (bootstrap)
    q[0, 0] = 0.4
    q[1, 3] = 2.0
    target, td = q_learning_update(q, 0, 0, 1.0, 1, False, True, 0.2, 0.95)
    expected_target = 1.0 + 0.95 * 2.0
    print(f"    Truncated:    target={target:.4f} (expected {expected_target:.4f}), "
          f"Q(0,0)={q[0,0]:.4f}  {'[OK]' if abs(target - expected_target) < 1e-6 else '[FAIL]'}")

    print("\n--- Training Q-learning (1500 episodes, seed 7) ---")
    history = train_q_learning(env, q_table, episodes=1500, seed=7)
    print(f"    Final epsilon         : {history['epsilon'][-1]:.4f}")
    print(f"    Episodes reaching goal: {sum(history['episode_success'])} / {len(history['episode_success'])}")
    print(f"    Mean episode return   : {np.mean(history['episode_return'][-200:]):.4f}")
    print(f"    Total invalid moves   : {sum(history['invalid_moves'])}")

    # Plot
    plot_training_history(
        history["episode_return"], "Q-learning: Episode Return", "Return", "qlearning_return.png"
    )
    plot_training_history(
        history["episode_success"], "Q-learning: Success Rate", "Success (1=yes)", "qlearning_success.png"
    )
    print("    Saved plots: qlearning_return.png, qlearning_success.png")

    # Greedy evaluation
    print("\n--- Greedy evaluation (epsilon=0, no learning) ---")
    path = greedy_trajectory(env, q_table)
    goal_reached = path[-1] == GOAL
    print(f"    Goal reached        : {goal_reached}")
    print(f"    Path length         : {len(path) - 1} steps")
    print(f"    Invalid moves       : {sum(1 for i in range(len(path)-1) if path[i+1] == path[i] and env.step(0)[1] == -1)}")
    print(f"    Trajectory          : {' -> '.join(f'({r},{c})' for r, c in path)}")

    print("\n--- Greedy trajectory on grid ---")
    print(env.render_grid(path))

    # Random policy comparison
    print("\n--- Random policy (100 episodes, seed 7) ---")
    rand_results = random_policy_eval(env, episodes=100, seed=7)
    print(f"    Successes           : {rand_results['successes']} / 100")
    print(f"    Timeouts            : {rand_results['timeouts']} / 100")
    if rand_results['steps_to_goal']:
        print(f"    Mean steps to goal  : {np.mean(rand_results['steps_to_goal']):.2f}")
    else:
        print(f"    Mean steps to goal  : N/A (no successes)")
    print(f"    Mean invalid moves  : {np.mean(rand_results['invalid_moves']):.2f}")

    # Comparison table
    greedy_invalid = 0
    for i in range(len(path) - 1):
        if path[i + 1] == path[i]:
            # Check if it was an invalid move
            e2 = WarehouseEnv()
            e2.position = path[i]
            _, r_test, _, _, info_test = e2.step(
                next(j for j, (dr, dc) in ACTION_DELTAS.items()
                     if path[i][0] + dr == path[i + 1][0] and path[i][1] + dc == path[i + 1][1]) if path[i + 1] != path[i] else 4
            )
            if info_test["invalid"]:
                greedy_invalid += 1

    print("\n--- Comparison: random vs greedy Q-policy ---")
    print(f"    {'Measure':<25}{'Random policy':>18}{'Greedy Q-policy':>18}")
    print(f"    {'-'*61}")
    print(f"    {'Goal reached':<25}{rand_results['successes']/100:>17.2%}{str(goal_reached):>18}")
    if rand_results['steps_to_goal']:
        print(f"    {'Steps to goal (if succ.)':<25}{np.mean(rand_results['steps_to_goal']):>18.2f}{(len(path)-1) if goal_reached else 'N/A':>18}")
    else:
        print(f"    {'Steps to goal (if succ.)':<25}{'N/A':>18}{(len(path)-1) if goal_reached else 'N/A':>18}")
    print(f"    {'Timeouts':<25}{rand_results['timeouts']:>18}{0 if goal_reached else 'N/A':>18}")
    print(f"    {'Invalid moves':<25}{np.mean(rand_results['invalid_moves']):>18.2f}{greedy_invalid:>18}")

    # Additional start test
    print("\n--- Additional start test: (0, 0) ---")
    path_extra = greedy_trajectory(env, q_table, start=(0, 0))
    print(f"    Goal reached : {path_extra[-1] == GOAL}")
    print(f"    Path length  : {len(path_extra) - 1}")
    print(f"    Path         : {' -> '.join(f'({r},{c})' for r, c in path_extra)}")

    # -----------------------------------------------------------------
    # Part II: DQN
    # -----------------------------------------------------------------
    if TORCH_AVAILABLE:
        print("\n" + "=" * 50)
        print("PART II — Deep Q-Network (single robot)")
        print("=" * 50)

        env2 = WarehouseEnv()
        dqn_history, online_net, target_net = train_dqn(env2, episodes=12000, seed=7)

        print(f"\n--- DQN training complete ---")
        print(f"    Final epsilon     : {dqn_history['epsilon'][-1]:.4f}")
        # Check last 500 steps for success
        recent = dqn_history["step_success"][-500:]
        print(f"    Success in last 500 steps: {sum(recent)} / 500")

        # Plot DQN
        plot_training_history(
            dqn_history["step_return"][::10], "DQN: Return (every 10 steps)", "Return", "dqn_return.png"
        )
        print("    Saved plot: dqn_return.png")

        print("\n--- Greedy DQN trajectory ---")
        dqn_path = greedy_dqn_trajectory(env2, online_net)
        dqn_goal = dqn_path[-1] == GOAL
        print(f"    Goal reached : {dqn_goal}")
        print(f"    Path length  : {len(dqn_path) - 1}")
        print(f"    Path         : {' -> '.join(f'({r},{c})' for r, c in dqn_path)}")
        print("\n--- DQN trajectory on grid ---")
        print(env2.render_grid(dqn_path))

        print("\n--- DQN vs Q-table comparison ---")
        print(f"    Q-table path length : {len(path) - 1}")
        print(f"    DQN path length     : {len(dqn_path) - 1}")
        print(f"    Q-table reached goal: {goal_reached}")
        print(f"    DQN reached goal    : {dqn_goal}")

        # DQN loss test
        print("\n--- DQN loss test (synthetic) ---")
        online_net.eval()
        target_net.eval()
        test_states = torch.zeros(3, 25)
        test_states[0, 0] = 1.0   # state 0
        test_states[1, 1] = 1.0   # state 1
        test_states[2, 2] = 1.0   # state 2
        test_actions = torch.tensor([0, 1, 2])
        test_rewards = torch.tensor([1.0, 5.0, 1.0])
        test_dones = torch.tensor([0.0, 1.0, 0.0])  # non-term, term, trunc

        with torch.no_grad():
            next_q_target = target_net(test_states).max(dim=1).values
        targets = test_rewards + 0.95 * next_q_target * (1 - test_dones)

        current_q = online_net(test_states).gather(1, test_actions.unsqueeze(1)).squeeze(1)
        loss = nn.MSELoss()(current_q, targets)
        print(f"    Targets computed: {targets.tolist()}")
        print(f"    Current Q(s,a)  : {current_q.tolist()}")
        print(f"    MSE loss        : {loss.item():.6f}")
        print("    (Target network detached: gradients do not flow into target)")

    else:
        print("\n[Skipping Part II — PyTorch not available]")

    # -----------------------------------------------------------------
    # Part III: Two robots
    # -----------------------------------------------------------------
    print("\n" + "=" * 50)
    print("PART III — Two robots and collision avoidance")
    print("=" * 50)

    print("\n--- Two-robot specification ---")
    print(f"    Robot A: start {START}, goal {GOAL}")
    print(f"    Robot B: start {GOAL}, goal {START}")
    print(f"    Joint actions: {NUM_ACTIONS}^2 = {NUM_ACTIONS**2}")
    print(f"    State: (posA, posB), encoded as 50-dim one-hot")

    print("\n--- Collision test cases ---")
    # Test cases from worksheet
    tests = [
        ((2, 1), (2, 3), 3, 2, "right A, left B -> should collide (swap)"),
        ((2, 1), (2, 2), 3, 2, "right A, left B -> should collide (same cell)"),
        ((2, 1), (2, 2), 3, 3, "right A, right B -> A at (2,2), B at (2,3) no collision"),
        ((2, 1), (2, 2), 0, 4, "up A, wait B -> no collision"),
    ]
    for pA, pB, aA, aB, desc in tests:
        nA, nB, r, coll, term, info = two_robot_step(pA, pB, GOAL, START, aA, aB)
        coll_str = "COLLISION" if coll else "ok"
        print(f"    A={pA} B={pB} | A:{ACTION_NAMES[aA]:5} B:{ACTION_NAMES[aB]:5} | "
              f"-> A={nA} B={nB} r={r:.1f} {coll_str}  [{desc}]")

    print("\n--- Robot at goal test ---")
    # Robot A at goal, should stay
    nA, nB, r, coll, term, info = two_robot_step(GOAL, (2, 2), GOAL, START, 3, 3)
    print(f"    A at goal (2,4), B at (2,2) | both right -> A={nA} B={nB} r={r:.1f} "
          f"invalidA={info['invalidA']}  [A should stay at goal]")

    if TORCH_AVAILABLE:
        print("\n--- Training two-robot DQN (60000 steps, seed 7) ---")
        # Two-robot DQN: 50 inputs, 25 outputs
        class TwoRobotDQN(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(50, 64),
                    nn.ReLU(),
                    nn.Linear(64, 64),
                    nn.ReLU(),
                    nn.Linear(64, NUM_ACTIONS**2),
                )
            def forward(self, x):
                return self.net(x)

        def state_to_two_robot_onehot(pA, pB):
            oh = torch.zeros(50)
            oh[state_index(pA)] = 1.0
            oh[25 + state_index(pB)] = 1.0
            return oh

        # Train two-robot DQN
        two_replay = ReplayBuffer(20000)
        two_online = TwoRobotDQN()
        two_target = TwoRobotDQN()
        two_target.load_state_dict(two_online.state_dict())
        two_target.eval()
        two_optimizer = optim.Adam(two_online.parameters(), lr=0.001)

        rng2 = np.random.default_rng(7)
        epsilon = 1.0
        epsilon_decay = (1.0 - 0.05) / (60000 * 0.8)
        pA, pB = START, GOAL
        pA_start, pB_start = START, GOAL

        two_history = {
            "step_return": [],
            "step_success": [],
            "step_collision": [],
            "epsilon": [],
        }

        total_steps = 0
        episode_return = 0.0
        episode_collision = False
        episode_success = False
        steps_in_episode = 0

        while total_steps < 60000:
            joint_oh = state_to_two_robot_onehot(pA, pB)
            if rng2.random() < epsilon:
                j = rng2.integers(NUM_ACTIONS**2)
            else:
                with torch.no_grad():
                    qv = two_online(joint_oh.unsqueeze(0)).squeeze(0)
                max_q = qv.max().item()
                best = (qv == max_q).nonzero(as_tuple=True)[0].tolist()
                j = rng2.choice(best) if len(best) > 1 else best[0]

            aA, aB = divmod(j, 5)
            nextA, nextB, r, coll, term, info = two_robot_step(pA, pB, GOAL, START, aA, aB)

            next_joint_oh = state_to_two_robot_onehot(nextA, nextB)
            done = float(term)
            two_replay.push(joint_oh, j, r, next_joint_oh, done)

            episode_return += r
            steps_in_episode += 1
            episode_collision = episode_collision or coll
            if term:
                if not coll and nextA == GOAL and nextB == START:
                    episode_success = True
                pA, pB = START, GOAL
            else:
                pA, pB = nextA, nextB

            total_steps += 1

            # Learning
            if total_steps >= 500 and total_steps % 4 == 0:
                if len(two_replay) >= 64:
                    states, actions, rewards, next_states, dones = two_replay.sample(64)
                    with torch.no_grad():
                        next_q = two_target(next_states).max(dim=1).values
                        targets = rewards + 0.95 * next_q * (1 - dones)
                    current_q = two_online(states).gather(1, actions.unsqueeze(1)).squeeze(1)
                    loss = nn.MSELoss()(current_q, targets)
                    two_optimizer.zero_grad()
                    loss.backward()
                    two_optimizer.step()
                    if total_steps % (250 * 4) == 0:
                        two_target.load_state_dict(two_online.state_dict())

            two_history["step_return"].append(episode_return)
            two_history["step_success"].append(episode_success)
            two_history["step_collision"].append(episode_collision)
            two_history["epsilon"].append(epsilon)

            if total_steps < 60000 * 0.8:
                epsilon = max(0.05, epsilon - epsilon_decay)

        print(f"    Final epsilon          : {epsilon:.4f}")
        recent_success = two_history["step_success"][-1000:]
        recent_coll = two_history["step_collision"][-1000:]
        print(f"    Success in last 1000 steps: {sum(recent_success)} / 1000")
        print(f"    Collisions in last 1000   : {sum(recent_coll)} / 1000")

        # Greedy two-robot trajectory
        print("\n--- Greedy two-robot trajectory ---")
        two_path = two_robot_greedy_trajectory(two_online, START, GOAL)
        finalA, finalB = two_path[-1]
        success = (finalA == GOAL and finalB == START) and not any(
            two_robot_step(t[0], t[1], GOAL, START,
                          divmod(next(j for j, (pa, pb) in enumerate(two_path[1:], 1)
                                   if (pa, pb) != t), 5)[0] if (pa, pb) != t else 4,
                          divmod(next(j for j, (pa, pb) in enumerate(two_path[1:], 1)
                                   if (pa, pb) != t), 5)[1] if (pa, pb) != t else 4)[1]
            for t in two_path[:-1]
        )
        print(f"    Success (both at goals): {finalA == GOAL and finalB == START}")
        print(f"    Steps                  : {len(two_path) - 1}")
        print("\n--- Two-robot trajectory (positions after each step) ---")
        for i, (a, b) in enumerate(two_path):
            marker_a = "*" if a == GOAL else "."
            marker_b = "*" if b == START else "."
            print(f"    Step {i:2d}: A={a} {marker_a}  B={b} {marker_b}")

        print("\n--- Two-robot grid visualization ---")
        for step_idx, (pa, pb) in enumerate(two_path):
            grid_lines = []
            for r in range(GRID_SIZE):
                row = ""
                for c in range(GRID_SIZE):
                    if (r, c) in OBSTACLES:
                        row += "#"
                    elif (r, c) == pa and (r, c) == pb:
                        row += "X"  # both robots
                    elif (r, c) == pa:
                        row += "A"
                    elif (r, c) == pb:
                        row += "B"
                    elif (r, c) == GOAL:
                        row += "G"
                    elif (r, c) == START:
                        row += "S"
                    else:
                        row += "."
                grid_lines.append(row)
            if step_idx < 10 or step_idx == len(two_path) - 1:
                print(f"    Step {step_idx}:")
                for line in grid_lines:
                    print(f"      {line}")
                print()

    else:
        print("\n[Skipping Part III — PyTorch not available]")

    print("\n" + "=" * 70)
    print("RL LAB complete")
    print("=" * 70)


if __name__ == "__main__":
    main()
