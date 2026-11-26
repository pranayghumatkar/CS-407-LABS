# AI Laboratory — Reinforcement Learning and Deep RL

**Student:** Pranay Ghumatkar | **Roll No:** 2024A3PS0328G
**Worksheet:** [RL_lab_2026.pdf](RL_lab_2026.pdf)

A warehouse robot navigation problem solved with **tabular Q-learning**, then
reimplemented as a **Deep Q-Network (DQN)**, and finally extended to a
**two-robot controller** with collision avoidance. The MDP is specified before
any code is generated; the LLM is used as an implementation assistant, and the
environment, TD update, and collision rules are tested independently.

## Files

| File | Purpose |
|---|---|
| `rl_warehouse.py` | Single-robot Q-learning, DQN, and two-robot collision avoidance (one program) |
| `ANSWERS.md` | Task 1–8 answers, MDP specification, design, prompts, test results, comparison tables and reflection |
| `results.txt` | Program output (training summary, greedy trajectories, tests) |
| `qlearning_return.png` | Q-learning training return (50-episode moving average) |
| `qlearning_success.png` | Q-learning success rate |
| `dqn_return.png` | DQN training return |
| `RL_lab_2026.pdf` | Worksheet |

## How to run

```bash
pip install numpy matplotlib torch        # CPU-only is enough
python rl_warehouse.py                   # prints results.txt, saves plots
```

Developed with Python 3.10+ and PyTorch (CPU).

See [ANSWERS.md](ANSWERS.md) for the full answers to Tasks 1–8.
