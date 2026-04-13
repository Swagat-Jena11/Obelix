import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import time
from collections import deque
from obelix import OBELIX

# ================= CONFIG =================
NUM_EPISODES = 2000
MAX_STEPS = 350

GAMMA = 0.995
LR = 1e-3
BATCH_SIZE = 128

EPS_START = 1.0
EPS_END = 0.01

STATE_DIM = 18
ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
NUM_ACTIONS = len(ACTIONS)

LOG_EVERY = 1

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= NETWORK =================
def make_net():
    return nn.Sequential(
        nn.Linear(STATE_DIM, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, NUM_ACTIONS),
    ).to(device)

q1, t1 = make_net(), make_net()
q2, t2 = make_net(), make_net()
q3, t3 = make_net(), make_net()

t1.load_state_dict(q1.state_dict())
t2.load_state_dict(q2.state_dict())
t3.load_state_dict(q3.state_dict())

opt1 = optim.Adam(q1.parameters(), lr=LR)
opt2 = optim.Adam(q2.parameters(), lr=LR)
opt3 = optim.Adam(q3.parameters(), lr=LR)

# ================= BUFFERS =================
buf1 = deque(maxlen=50000)
buf2 = deque(maxlen=50000)
buf3 = deque(maxlen=50000)

# ================= HELPERS =================
def epsilon_schedule(ep):
    return max(EPS_END, EPS_START * (1 - ep / NUM_EPISODES))

# ================= TRAIN =================
def train():

    env = OBELIX(
        scaling_factor=5,
        arena_size=500,
        max_steps=MAX_STEPS,
        wall_obstacles=False,
        difficulty=2,
    )

    rng = np.random.default_rng(0)

    success_total = 0
    start_time = time.time()

    for ep in range(NUM_EPISODES):

        obs = env.reset()
        epsilon = epsilon_schedule(ep)

        total_reward = 0
        done = False

        # ===== PHASE =====
        phase = 1
        detect_counter = 0
        found_once = False

        # ===== STEP TRACKING =====
        find_step = None
        attach_step = None
        push_step = None

        for step in range(MAX_STEPS):

            obs_norm = obs / (np.linalg.norm(obs) + 1e-8)

            # ===== SELECT NETWORK =====
            if phase == 1:
                q, t, opt, buf = q1, t1, opt1, buf1
                #print("Network 'Find'")
            elif phase == 2:
                q, t, opt, buf = q2, t2, opt2, buf2
                #print("Switched to 'Attach'")
            else:
                q, t, opt, buf = q3, t3, opt3, buf3
                #print("Network 'Push'")

            # ===== ACTION =====
            if rng.random() < epsilon:
                action_idx = rng.integers(NUM_ACTIONS)
            else:
                with torch.no_grad():
                    s = torch.tensor(obs_norm, dtype=torch.float32).to(device)
                    action_idx = int(q(s).argmax().item())

            action = ACTIONS[action_idx]

            if ep%20 >= 17:
                next_obs, reward, done = env.step(action, render=False)
            else:
                next_obs, reward, done = env.step(action, render=False)

            total_reward += reward  # 

            # =========================
            # PHASE LOGIC
            # =========================
            box_detected = (next_obs[:16] > 0).any()

            # ---- FIND PHASE ----
            if phase == 1:

                if box_detected:
                    detect_counter += 1

                    if not found_once:
                        total_reward += 5   # ONLY allowed shaping
                        found_once = True
                        find_step = step

                else:
                    detect_counter = 0
                    find_step = step

                if detect_counter >= 3:
                    phase = 2

            # ---- ATTACH PHASE ----
            elif phase == 2:

                # environment gives +50 on attach
                if reward >= 50 and attach_step is None:
                    attach_step = step
                    phase = 3

                #elif not box_detected:
                #    phase = 1  # fallback

            # ---- PUSH PHASE ----
            elif phase == 3:

                # environment gives +2000 on success
                #if reward != -1.0:
                #    print("Reward:", reward)
                if reward >= 1500:
                    push_step = step
                    success_total += 1

            # =========================
            # STORE TRANSITION
            # =========================
            next_obs_norm = next_obs / (np.linalg.norm(next_obs) + 1e-8)
            buf.append((obs_norm, action_idx, reward, next_obs_norm, done))

            # =========================
            # TRAIN
            # =========================
            if len(buf) > BATCH_SIZE:
                batch = random.sample(buf, BATCH_SIZE)
                s, a, r, ns, d = zip(*batch)

                s = torch.from_numpy(np.array(s, dtype=np.float32)).to(device)
                a = torch.from_numpy(np.array(a, dtype=np.int64)).to(device)
                r = torch.from_numpy(np.array(r, dtype=np.float32)).to(device)
                ns = torch.from_numpy(np.array(ns, dtype=np.float32)).to(device)
                d = torch.from_numpy(np.array(d, dtype=np.float32)).to(device)

                q_vals = q(s).gather(1, a.unsqueeze(1)).squeeze()

                with torch.no_grad():
                    next_q = t(ns).max(1)[0]
                    target = r + GAMMA * next_q * (1 - d)

                loss = nn.MSELoss()(q_vals, target)

                opt.zero_grad()
                loss.backward()
                opt.step()

            obs = next_obs

            if done:
                break

        # ===== TARGET UPDATE =====
        if ep % 20 == 0:
            t1.load_state_dict(q1.state_dict())
            t2.load_state_dict(q2.state_dict())
            t3.load_state_dict(q3.state_dict())

        elapsed = time.time() - start_time

        # ===== LOGGING =====
        print(
            f"Ep {ep} | Reward {total_reward:.1f} | Steps {step} | "
            f"Find {find_step} | Attach {attach_step} | Push {push_step} | "
            f"Success {success_total} | Time {elapsed:.1f}s"
        )
    
    torch.save({
    "q1": q1.state_dict(),
    "q2": q2.state_dict(),
    "q3": q3.state_dict()
    }, "weights_no_wall.pth")

    print("Weights saved to weights_no_wall.pth")

# ================= MAIN =================
if __name__ == "__main__":
    train()