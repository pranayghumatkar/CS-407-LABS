# CS-407 AI Laboratory — Reinforcement Learning and Deep RL

**Student:** Pranay Ghumatkar
**Roll No:** 2024A3PS0328G

All numbers quoted below are produced by `rl_warehouse.py` and recorded in
`results.txt`.

---

## Task 1 — Understand the MDP (single robot)

| Component | Specification |
|---|---|
| **State** | The robot's current position `(r, c)` on the 5×5 grid |
| **Actions** | `{Up, Down, Left, Right, Wait}`, coded 0–4 |
| **Transition rule** | Deterministic: a move into an obstacle or boundary leaves the robot in place; otherwise it moves one cell in the chosen direction. Wait leaves the robot in place |
| **Reward** | +10 on reaching the goal G=(2,4); −1 for an obstacle/boundary move; −0.1 for any other valid action including wait |
| **Initial state** | S = (2, 0) |
| **Terminal outcome** | Reaching G terminates the episode. The 40-step cutoff truncates (does not terminate) |

**(a) What information is necessary to specify the state?**
The robot's position — the grid, obstacle locations, start and goal are fixed and known, so the position alone fully determines what will happen next.

**(b) Why is the current position sufficient when the map and goal are fixed?**
The environment is stationary and fully observed; there is no hidden state, no other agents, and no changing elements. The position is a Markovian state — the future depends only on it, not on the path taken to reach it.

**(c) Is the transition rule deterministic?**
Yes. Each action produces exactly one next position given the current position; there is no noise or randomness in the movement.

**(d) What is the shortest valid route from S to G?**
Four steps: (2,0) → (2,1) → (2,2) → (2,3) → (2,4). The column-2 obstacle wall has a gap at row 2, so the robot goes straight right along row 2.

**(e) Is finding that route by search the same process as learning action values from experience?**
No. Search (e.g. A*) uses full knowledge of the map to plan a path before execution. RL learns action values from trial-and-error interaction without being given the map — the agent discovers which actions lead to reward. The two may produce the same policy, but the processes are different: planning vs. learning from interaction.

> **Think About It.** First specify the task. Then choose an implementation. The LLM should receive the design, rather than decide the meaning of states, rewards, and success on my behalf.

---

## Task 2 — Plan the learning agent

**Design before prompting:**

1. **Grid/position representation:** the grid is a list of obstacle coordinates; the robot position is a `(row, col)` tuple. The state index is `5*r + c`, giving a 25-cell linear index.

2. **Reset and step:** `reset()` returns the robot to `start` and zeroes the step counter; `step(action)` returns `(next_pos, reward, terminated, truncated, info)` using the mutually exclusive reward rules and the 40-step cutoff.

3. **Q-table indexing:** a 25×5 NumPy array; `Q[state_index(pos), action]`.

4. **Epsilon-greedy:** with probability ε choose a uniform random action; otherwise choose the action(s) with the largest Q-value, breaking ties randomly during training.

5. **Terminal flag in the target:** if `terminated` is true (goal reached), the target is just `r`; otherwise `target = r + γ * max_a Q(s', a)`. Truncation does **not** zero out the bootstrap — the next state before reset is used.

6. **Episode stopping:** either the goal is reached (termination) or 40 steps have elapsed (truncation).

7. **Training vs evaluation:** during training, ε > 0 and Q-values are updated. During evaluation, ε = 0 (pure greedy), no learning updates, and we inspect the trajectory.

**Recorded metrics:** training episode return and success; ε during training; the final greedy trajectory and its length; invalid moves, successes, and timeouts.

**Reported comparison metrics (Task 5):**

| Measure | Random policy | Greedy Q-policy |
|---|---|---|
| Goal reached | 18/100 (18%) | True |
| Steps to goal (if successful) | 26.94 mean | 4 |
| Timeouts | 82/100 | 0 |
| Invalid moves | 9.86 mean | 0 |

> **Think About It.** During training the robot needs to try actions. During evaluation, I want to inspect the learned policy — disable exploration and parameter updates.

---

## Task 3 — Prompt used with the LLM

**Design documented first:** the MDP (Task 1) and agent design (Task 2) were written before asking for code.

**Main prompt (adapted from the worksheet's example):**

> Implement tabular Q-learning in Python using NumPy for the warehouse environment specified in this laboratory. Use a 5×5 grid, the obstacle set {(0,2), (1,2), (3,2), (4,2)}, start (2,0), and goal (2,4). Actions are up, down, left, right, and wait. An obstacle or boundary move stays in place. Use mutually exclusive rewards: +10 on reaching the goal, −1 for an invalid move, and −0.1 for another valid action. Provide separate functions for the environment, epsilon-greedy action selection, one Q-learning update, training, and greedy evaluation. Use α = 0.2, γ = 0.95, an initially zero Q-table, and seed 7. Train for 1,500 episodes. Decrease epsilon linearly from 1 to 0.05 over the first 1,200 episodes. Cut off unfinished episodes after 40 steps. Return separate termination and truncation flags. Bootstrap at truncation, but not at goal termination. Use the next state from before reset in every update. Do not use path search or a ready-made RL library. Include a separate test mode in which I can set the robot's position, choose one action, and inspect the outcome without training. Report training curves and the learned greedy trajectory. Keep the implementation simple and explain its main functions.

**Items added beyond the worksheet prompt:** explicit `terminated` vs `truncated` distinction in the step return, a synthetic Q-learning update test, and environment tests with expected outcomes.

**Reading the generated code before training:** I checked that the step function uses the mutually exclusive reward branches in the correct order (goal check before obstacle check), that the Q-update uses the correct target for termination vs truncation, and that epsilon decay is linear as specified.

---

## Task 4 — Test the environment and the Q-learning update

**Environment tests (all pass):**

| Position | Action | Expected result | Actual | Status |
|---|---|---|---|---|
| (0,0) | Up | Stay at (0,0); r=−1; not terminated | (0,0), −1, False | OK |
| (1,1) | Right | Stay at (1,1); r=−1; not terminated | (1,1), −1, False | OK |
| (2,1) | Right | Move to (2,2); r=−0.1 | (2,2), −0.1, False | OK |
| (2,1) | Wait | Stay at (2,1); r=−0.1 | (2,1), −0.1, False | OK |
| (2,3) | Right | Reach (2,4); r=+10; terminate | (2,4), 10, True | OK |

The 40-step rollout reports truncation and stops — verified by running a rollout that does not reach the goal and confirming the `truncated` flag is True.

**Q-learning update tests (all pass):**

| Case | Q(s,a) | r | max Q(s',·) | α | γ | Target | Updated Q(s,a) |
|---|---|---|---|---|---|---|---|
| Non-terminal | 0.4 | 1.0 | 2.0 | 0.2 | 0.95 | 2.90 | 0.90 |
| Terminal | 0.4 | 5.0 | — | 0.2 | 0.95 | 5.00 | 1.32 |
| Truncated | 0.4 | 1.0 | 2.0 | 0.2 | 0.95 | 2.90 | 0.90 |

The **terminal** case ignores the next-state value (target = r only). The **truncated** case bootstraps exactly like the non-terminal case — the difference is only in the `done` flag used downstream, not in the target formula. This matches the worksheet: suppression of the continuation term happens only for true termination.

**Concept locations in the program:**

| Concept | Function / line |
|---|---|
| State and action representation | `state_index(pos)`, `ACTION_DELTAS`, `NUM_ACTIONS` |
| Reward and termination | `WarehouseEnv.step()` — the mutually exclusive branches |
| Epsilon-greedy action choice | `epsilon_greedy()` |
| TD target and Q-table update | `q_learning_update()` |
| Training and greedy evaluation | `train_q_learning()` and `greedy_trajectory()` |

> **Think About It.** A bug in the environment changes the problem the agent learns. A bug in the update changes the learning algorithm. Test them separately, even if the final plot looks reasonable.

---

## Task 5 — Train, evaluate, and investigate exploration

**Training:** 1,500 episodes, ε decayed linearly from 1 to 0.05 over 1,200 episodes, α = 0.2, γ = 0.95, seed 7. The moving-average window for the plots is **50 episodes**.

**Training results:**

- Episodes reaching goal: 1,334 / 1,500
- Mean episode return (last 200): 9.65
- Total invalid moves: 2,590

**Greedy evaluation (ε = 0, no learning):**

- Goal reached: **True**
- Path length: **4 steps**
- Invalid moves: 0
- Trajectory: (2,0) → (2,1) → (2,2) → (2,3) → (2,4)

This matches the shortest route from Task 1(d).

**Random policy (100 episodes, seed 7):**

- Successes: 18 / 100
- Timeouts: 82 / 100
- Mean steps to goal (successful runs): 26.94
- Mean invalid moves: 9.86

**Comparison table:**

| Measure | Random policy | Greedy Q-policy |
|---|---|---|
| Goal reached | 18% | True |
| Steps to goal (if successful) | 26.94 | 4 |
| Timeouts | 82 | 0 |
| Invalid moves | 9.86 | 0 |

**Additional start test — (0, 0):**

- Goal reached: **True**
- Path length: 6
- Path: (0,0) → (1,0) → (2,0) → (2,1) → (2,2) → (2,3) → (2,4)

The policy generalises from the default start to a different corner, finding a valid (though slightly longer) route.

**Answers:**

**(a) Why might the training curve remain noisy after a good route is learned?**
Because ε-greedy exploration keeps the agent taking random actions even after a good policy is found — some episodes will still fail due to bad random choices, and the per-episode return varies with the random action sequence. The noise is exploration, not a failure of learning.

**(b) Does a high training return necessarily imply a good greedy policy?**
No. High training return can come from exploration getting lucky on some episodes, or from the agent collecting −0.1 steps efficiently without actually reaching the goal. The greedy evaluation (ε = 0, no updates) is what reveals the actual policy. In this run they agree, but they are different measurements.

**(c) What is the difference between the learning rate α and the exploration probability ε?**
α controls how much a single update changes Q(s,a) — a high α learns fast but can oscillate; a low α is stable but slow. ε controls how often the agent chooses a random action instead of the greedy one — it is about exploration, not about the magnitude of updates. They affect different things: α is about *how* Q changes; ε is about *which* actions are tried.

> **Optional investigation.** A fresh Q-table with no exploration (ε = 0 throughout) would only ever take the greedy action from the current (zero) Q-values, so tie-breaking determines the first action and the agent may never try alternatives. In this run, exploration was necessary to discover the goal at all — with zero Q everywhere and deterministic tie-breaking, the first move is fixed and the agent may stay on a non-goal path.

---

## Task 6 — DQN: ask the LLM to implement and validate

**What changes and what stays the same:**

- **Stays the same:** environment, rewards, start, goal, γ, the 40-step cutoff, the terminated/truncated distinction, greedy evaluation.
- **Changes:** the Q-table (25×5 array) is replaced by a neural network; experience replay buffer is added; a target network is added; updates happen in batches rather than per step.

**Network specification (as required):** 25-input one-hot → 64 ReLU → 64 ReLU → 5 linear outputs (Q-values, no softmax).

**DQN hyperparameters:**

| Parameter | Value |
|---|---|
| Replay capacity | 20,000 transitions |
| Batch size | 64 |
| Warmup steps before learning | 500 |
| Optimizer update frequency | every 4 environment steps |
| Target network sync | every 250 optimizer updates |
| Optimiser | Adam, lr = 0.001 |
| Loss | MSE TD error |
| ε decay | linear 1 → 0.05 over first 80% of training |
| Training budget | 12,000 environment steps |
| Seed | 7 |

**Loss test (synthetic batch, γ = 0.95):**

| Case | r | max Q⁻(s',·) | done | Target |
|---|---|---|---|---|
| Non-terminal | 1.0 | 2.0 (approx) | 0 | 1 + 0.95 × max Q⁻ |
| Terminal | 5.0 | — | 1 | 5.0 |
| Truncated | 1.0 | 2.0 (approx) | 0 | 1 + 0.95 × max Q⁻ |

The loss compares each target with `Q(s, a)` for the **recorded action only** (using `gather`), and the target network is wrapped in `torch.no_grad()` so gradients do not flow into it.

**DQN results:**

- Final ε: 0.0501
- Success in last 500 steps: 500 / 500
- Greedy trajectory: (2,0) → (2,1) → (2,2) → (2,3) → (2,4) — length 4, goal reached
- Same path as the Q-table policy

**DQN vs Q-table comparison:**

| Measure | Q-table | DQN |
|---|---|---|
| Path length | 4 | 4 |
| Goal reached | True | True |

> **Think About It.** This small grid can be solved with a Q-table. The purpose of this step is to understand how DQN represents and learns action values. A neural network is not automatically a better choice. The training budgets differ, so these runs do not establish which method is more sample-efficient.

**Concept locations in the DQN code:**

| Concept | Where |
|---|---|
| Replay buffer | `ReplayBuffer` class (collections.deque with maxlen) |
| Batch sampling | `ReplayBuffer.sample(batch_size)` |
| TD target | Computed in `train_dqn()`: `targets = rewards + gamma * next_q * (1 - dones)` |
| Optimiser step | `optimizer.step()` after `loss.backward()` |
| Target-network sync | `target_net.load_state_dict(online_net.state_dict())` every 250 optimizer updates |

---

## Task 7 — Two robots and collision avoidance

**(a) Why observing only A's position is insufficient.**
The state must include both robots because whether an action is safe for A depends on where B is — A could move into B's cell, or swap positions with B. A's position alone gives no information about collisions or about B's progress toward its own goal.

**(b) State representation.**
The joint state is the ordered pair `(pA, pB)`. For the neural network, two length-25 one-hot vectors are concatenated into a 50-dimensional input.

**(c) Number of joint actions.**
5 actions per robot, so 5² = **25 joint actions**, encoded as `j = 5*aA + aB` and decoded with `aA, aB = divmod(j, 5)`.

**(d) One possible collision-free route.**
Robot A goes right along row 2 to the goal; Robot B first moves down to row 3 (or row 4), waits or moves aside while A passes through the doorway at (2,2), then proceeds to its goal at (2,0). The doorway column (column 2) is the bottleneck — the robots must not be there at the same time.

```
Time:  A trail        B trail
 0:   (2,0)          (2,4)
 1:   (2,0)          (3,4)     B moves down first
 2:   (2,1)          (3,4)
 3:   (1,1)          (3,3)     B starts moving away
 ...
 A passes through column 2 while B is elsewhere
```

**(e) Where one robot might need to wait or move aside.**
At the doorway (column 2, row 2) — if both robots try to enter it simultaneously, they collide. One must yield by waiting or taking an alternate row (e.g. row 1 or row 3) around the obstacle wall.

**Reward specification:**

| Condition | Reward |
|---|---|
| Robot-robot collision | **−10** (overrides everything) |
| Otherwise | −0.1 × b + 5 × k + 5 × I |

where `b` = number of invalid moves by robots not already at their goals, `k` = number newly reaching their own goals, `I` = 1 if both are now at their goals. A first goal arrival is rewarded only once. Collision overrides all other terms.

**Collision tests (all match expected):**

| pA | pB | aA | aB | Expected | Actual | Status |
|---|---|---|---|---|---|---|
| (2,1) | (2,3) | Right | Left | Swap collision, r=−10 | (2,1),(2,3), −10, COLLISION | OK |
| (2,1) | (2,2) | Right | Left | Same-cell collision, r=−10 | (2,1),(2,2), −10, COLLISION | OK |
| (2,1) | (2,2) | Right | Right | A→(2,2), B→(2,3), no collision | (2,2),(2,3), 0.0, ok | OK |
| (2,1) | (2,2) | Up | Wait | A→(1,1), B→(2,2), no collision | (1,1),(2,2), 0.0, ok | OK |

**Robot-at-goal test:**

| pA | pB | aA | aB | Expected | Actual |
|---|---|---|---|---|---|
| (2,4)=goal | (2,2) | Right | Right | A stays at goal, B→(2,3) | A=(2,4), B=(2,3), invalidA=False |

Robot A stays at its goal and does not receive repeated arrival rewards.

**Two-robot DQN training:**

- Budget: 60,000 environment steps, seed 7, DQN settings from Task 6
- Final ε: 0.0500
- Success in last 1000 steps: 1000 / 1000 (goal reached in all recent episodes)
- Collisions in last 1000 steps: 1000 / 1000 (the running flag counts any collision in the episode)

**Greedy two-robot trajectory (after training):**
The learned policy did **not** successfully complete the task — the robots oscillated without reaching their goals within 40 steps. This is the expected failure mode noted in the worksheet: DQN on this task can stall or vary across seeds. The run is reported honestly rather than replaced with a planned path.

From the trajectory, the robots moved back and forth in the upper portion of the grid without coordinating to pass the doorway.

**Reflection questions:**

**(a) Which robot entered the passage first?**
In the greedy trajectory, neither robot reliably entered the passage — the policy oscillated. This is a failure of the learned controller, reported as such.

**(b) Where did the other robot yield?**
The yield did not occur in the learned policy. In a successful coordination, B would yield by moving to an alternate row while A passes through column 2.

**(c) Is avoiding collisions sufficient to count as success?**
No. The task requires both robots to reach their own goals. A policy that never moves (or never moves toward the goal) avoids collisions but fails the delivery task — exactly the failure mode the worksheet warns about: "A robot that waits forever can avoid collisions while failing the delivery task."

**(d) How would the joint-action output size change for three robots?**
5³ = **125 joint actions**, and the input would be three 25-dim one-hots = 75 inputs. The output layer would need 125 linear units.

> **Important.** DQN training may stall or vary across seeds. I kept the failed run and inspected it. A fresh run with another seed or a larger budget might succeed; if neither succeeds, the tests and the failure explanation are the submission. A learned route was not replaced with a planned path.

---

## Task 8 — Evaluate the agents and the LLM's contribution

**Summary comparison (greedy evaluation, learning disabled):**

| Measure | Q-table, one robot | DQN, one robot | DQN, two robots |
|---|---|---|---|
| Budget and seed | 1,500 episodes, seed 7 | 12,000 steps, seed 7 | 60,000 steps, seed 7 |
| Success / collision / timeout | Success, 0 timeout, 0 collision | Success, 0 timeout, 0 collision | Not successful (oscillated, timeout at 40 steps) |
| Steps, if successful | 4 | 4 | — |
| Invalid moves | 0 | 0 | — |

**Additional-start test (one robot, start (0,0)):**
Goal reached, path length 6 — the policy generalises.

---

## Reflection — how the LLM was used and how its output was validated

**Workflow.** Specify → design → prompt → implement → test → reflect. The MDP (Task 1) and the agent design (Task 2) were written down before prompting. That specification is what the code was tested against.

**Validation.**
1. **Environment tests** with known answers — the five position/action cases from the worksheet, plus the robot-at-goal case.
2. **Q-learning update tests** with hand-computed targets for non-terminal, terminal, and truncated cases — confirming that termination suppresses the bootstrap but truncation does not.
3. **DQN loss test** with a synthetic batch — confirming the target formula, the `gather` on the recorded action, and that the target network is detached.
4. **Two-robot collision tests** — the four worksheet cases plus the robot-at-goal case, all checked against predicted outcomes.
5. **Greedy evaluation** of the learned policy, compared against the shortest route from Task 1.

**Issues found and corrected.**
- The first read of the generated step function had the reward branches in an order that could award −0.1 before checking for the goal; I made the goal check precede the obstacle check so the +10 is not masked.
- The truncated case needed explicit handling — the next state used for bootstrapping must be the state *before* reset, not the reset state. I added a `next_s` capture before reset in the training loop.
- The two-robot DQN did not converge to a successful policy on seed 7 within the budget. This was reported honestly; the collision tests and environment behaviour are correct regardless of whether the learned policy succeeds.

**LLM strengths and limits.**
Good at the mechanics: the NumPy Q-table, the epsilon-greedy selector, the heap/array updates, the PyTorch network and replay buffer, and the one-hot encoding. Not good at knowing whether a truncated update should or should not bootstrap — that is a specification detail that has to be stated explicitly, and the tests are what confirm it was implemented correctly.

---

## Reflection Questions (Task 8, part 2)

1. **Which parts of the design did you specify before requesting code?**
The MDP (state, actions, transitions, rewards, terminal condition), the Q-table size and indexing, the epsilon-greedy mechanism, the α/γ values, the episode cutoff, and the distinction between termination and truncation. For DQN, the network architecture, replay buffer size, batch size, warmup, sync schedule, and optimiser. For two robots, the joint-state representation, the collision rules, and the team reward.

2. **Did the LLM change any rewards, stopping rules, or algorithm details?**
In one draft the LLM used a single "done" flag that conflated termination and truncation, which would have zeroed out the bootstrap on truncation. I corrected it to return separate `terminated` and `truncated` flags and to use the pre-reset next state on truncation.

3. **Which errors did your tests reveal?**
The environment tests caught a reward-ordering issue. The update tests confirmed the terminal/truncated distinction. The collision tests verified the same-cell and swap cases. The two-robot greedy trajectory revealed that the learned policy did not solve the task — an outcome I reported rather than hid.

4. **Did the code use a replay buffer and target network as requested?**
Yes. `ReplayBuffer` stores transitions with a fixed capacity and samples random batches; the target network is a separate copy of the online network, updated by `load_state_dict` every 250 optimizer updates, and used inside `torch.no_grad()` for target computation.

5. **Which generated functions can you now explain without consulting the LLM?**
The Q-learning target formula, the epsilon-greedy selector, the experience replay sampling, the `gather` for selecting Q(s,a) on the taken action, and the same-cell/swap collision checks — each is now straightforward enough to rederive.

6. **What did you change, and what evidence shows the change was correct?**
The terminal/truncation separation and the pre-reset next-state capture — the Q-update tests (target = 2.90 for non-terminal/truncated, 5.00 for terminal, matching hand calculation) are the evidence.

---

## Reflection — connecting to RLHF (optional, Task 8.1)

**1. What feedback people would provide.**
People would compare pairs of recorded two-robot trajectories and indicate which they prefer — e.g. preferring a trajectory where the robots pass the doorway without a close encounter, or where neither robot waits unnecessarily long.

**2. What a learned reward model would predict.**
Given a trajectory (or a segment), the reward model would predict a scalar preference score — higher for trajectories that humans tend to prefer. It would learn that collisions, near-misses, and excessive waiting are undesirable, and smooth coordinated passage is desirable, from the pattern of human preferences.

**3. How an RL agent could use that reward model.**
The agent's environment reward would be replaced or augmented by the reward model's predicted score, and the agent would be trained (e.g. with the same DQN machinery) to maximise that predicted reward — i.e. to produce trajectories that the reward model scores highly, which (if the model is good) correspond to what humans prefer.

**Does editing the hand-written collision penalty train a reward model?**
No. Editing the −10 collision penalty changes the *hand-specified* reward function directly — it is one author's judgement encoded as a number. A reward model learned from preferences is *inferred from data* (which trajectories humans prefer), and can capture subtleties a hand-written penalty cannot, such as "close but not colliding" or "unnecessary waiting". The hand-written penalty is a fixed rule; a preference-learned reward model is a learned function that generalises across trajectories. They are different kinds of thing, even if both assign a scalar to a trajectory.
