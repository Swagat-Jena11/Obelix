"""
trainer.py

Tabular Q-learning trainer with detailed logging.
"""

import numpy as np
import pickle
import time
from collections import defaultdict
from obelix import OBELIX
import time

# ================= CONFIG =================
NUM_EPISODES = 600
MAX_STEPS = 300

ALPHA = 0.1
GAMMA = 0.995

EPS_START = 1.0
EPS_END = 0.05

SAVE_PATH = "q_table.pkl"

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
NUM_ACTIONS = len(ACTIONS)

LOG_EVERY = 10      # episode logging frequency
DEBUG_STEPS = False # set True to print per-step info


# ================= Q TABLE =================
Q = defaultdict(lambda: np.zeros(NUM_ACTIONS))


# ================= HELPERS =================
def obs_to_state(obs):
    return tuple(obs.astype(int))


def epsilon_schedule(ep):
    return max(EPS_END, EPS_START * (1 - ep / NUM_EPISODES))


# ================= TRAIN =================
def train():

    env = OBELIX(
        scaling_factor=5,
        arena_size=500,
        max_steps=MAX_STEPS,
        wall_obstacles=False,
        difficulty=0,
    )

    rng = np.random.default_rng(0)

    reward_history = []
    success_total = 0
    visited_states_global = set()

    zero_state = tuple([0]*18)

    start_time = time.time()

    for ep in range(NUM_EPISODES):

        obs = env.reset()
        state = obs_to_state(obs)

        epsilon = epsilon_schedule(ep)

        total_reward = 0
        visited_states_episode = set()

        for step in range(MAX_STEPS):

            visited_states_episode.add(state)
            visited_states_global.add(state)

            # ===== ACTION =====
            if state == zero_state:
                if rng.random() < 0.7:
                    action_idx = rng.choice([0,1,3,4])   # rotate
                else:
                    action_idx = 2   # forward
            else:
                if rng.random() < epsilon:
                    action_idx = rng.integers(NUM_ACTIONS)
                else:
                    action_idx = int(np.argmax(Q[state]))

            action = ACTIONS[action_idx]

            #t0 = time.time()
            next_obs, reward, done = env.step(action, render=False)
            #t1 = time.time()

            #print(f"Step time: {(t1 - t0)*1000:.2f} ms")

            reward_scaled = reward / 2000.0
            next_state = obs_to_state(next_obs)

            # ===== Q UPDATE =====
            Q[state][action_idx] += ALPHA * (
                reward_scaled
                + GAMMA * np.max(Q[next_state])
                - Q[state][action_idx]
            )

            total_reward += reward_scaled

            if reward > 1500:   # SUCCESS EVENT
                success_total += 1

            if DEBUG_STEPS and step % 50 == 0:
                print(
                    f"Ep {ep} Step {step} | "
                    f"StateBits={sum(state)} | "
                    f"Reward={reward}"
                )

            state = next_state

            if done:
                break

        reward_history.append(total_reward)

        # ===== EPISODE LOGGING =====
        if (ep+1) % LOG_EVERY == 0:

            avg_reward = np.mean(reward_history[-LOG_EVERY:])
            elapsed = time.time() - start_time

            print(
                f"\nEpisode {ep+1}/{NUM_EPISODES}"
                f"\n AvgReward(last{LOG_EVERY}) = {avg_reward:.3f}"
                f"\n EpisodeReward = {total_reward:.3f}"
                f"\n UniqueStates(ep) = {len(visited_states_episode)}"
                f"\n UniqueStates(total) = {len(visited_states_global)}"
                f"\n QTableSize = {len(Q)}"
                f"\n SuccessCount = {success_total}"
                f"\n Epsilon = {epsilon:.3f}"
                f"\n TimeElapsed = {elapsed:.1f}s"
            )

    return reward_history


# ================= SAVE =================
def save_q():
    with open(SAVE_PATH, "wb") as f:
        pickle.dump(dict(Q), f)
    print("\nQ-table saved.")


# ================= MAIN =================
if __name__ == "__main__":
    train()
    save_q()