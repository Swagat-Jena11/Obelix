import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import time
from collections import deque
from obelix import OBELIX

# ================= CONFIG =================
NUM_EPISODES = 1000
MAX_STEPS = 400

GAMMA = 0.975
LR = 5e-4
BATCH_SIZE = 128

EPS_START = 0.3
EPS_END = 0.02

STATE_DIM = 19  # +1 feature
ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
NUM_ACTIONS = len(ACTIONS)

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

# ================= LOAD PRETRAINED =================
q1, t1 = make_net(), make_net()
q2, t2 = make_net(), make_net()
q3, t3 = make_net(), make_net()

pretrained = torch.load("weights_no_wall.pth", map_location=device)

def safe_load(model, weights):
    new_state = model.state_dict()
    for k in weights:
        if k in new_state and weights[k].shape == new_state[k].shape:
            new_state[k] = weights[k]
    model.load_state_dict(new_state)

safe_load(q1, pretrained["q1"])
safe_load(q2, pretrained["q2"])
safe_load(q3, pretrained["q3"])

t1.load_state_dict(q1.state_dict())
t2.load_state_dict(q2.state_dict())
t3.load_state_dict(q3.state_dict())

# ================= PARTIAL FREEZE =================
def freeze_first_layer(model):
    for name, param in model.named_parameters():
        if "0" in name:
            param.requires_grad = False

freeze_first_layer(q1)
freeze_first_layer(q2)
freeze_first_layer(q3)

opt1 = optim.Adam(filter(lambda p: p.requires_grad, q1.parameters()), lr=LR)
opt2 = optim.Adam(filter(lambda p: p.requires_grad, q2.parameters()), lr=LR)
opt3 = optim.Adam(filter(lambda p: p.requires_grad, q3.parameters()), lr=LR)

# ================= BUFFERS =================
buf1 = deque(maxlen=50000)
buf2 = deque(maxlen=50000)
buf3 = deque(maxlen=50000)

# ================= HELPERS =================
def epsilon_schedule(ep):
    return max(EPS_END, EPS_START * (1 - ep / NUM_EPISODES))

def add_feature(obs):
    signal = np.sum(obs[:16])
    return np.append(obs, signal)

# ================= TRAIN =================
def train():

    env = OBELIX(
        scaling_factor=5,
        arena_size=500,
        max_steps=MAX_STEPS,
        wall_obstacles=True,
        difficulty=2,
    )

    rng = np.random.default_rng(0)
    start_time = time.time()
    success_total = 0

    for ep in range(NUM_EPISODES):

        obs = env.reset()
        epsilon = epsilon_schedule(ep)

        total_reward = 0

        phase = 1
        detect_counter = 0

        for step in range(MAX_STEPS):

            obs_ext = add_feature(obs)
            obs_norm = obs_ext / (np.linalg.norm(obs_ext) + 1e-8)

            # ===== SELECT NETWORK =====
            if phase == 1:
                q, t, opt, buf = q1, t1, opt1, buf1
            elif phase == 2:
                q, t, opt, buf = q2, t2, opt2, buf2
            else:
                q, t, opt, buf = q3, t3, opt3, buf3

            # ===== ACTION =====
            if rng.random() < epsilon:
                signal = np.sum(obs[:16])

                if phase == 1:
                    if signal > 10:
                        action_idx = rng.choice([0,1,3,4])
                    else:
                        action_idx = rng.choice(
                            [0,1,2,3,4],
                            p=[0.1,0.2,0.4,0.2,0.1]
                        )
                else:
                    action_idx = rng.integers(NUM_ACTIONS)
            else:
                with torch.no_grad():
                    s = torch.tensor(obs_norm, dtype=torch.float32).to(device)
                    action_idx = int(q(s).argmax().item())

            action = ACTIONS[action_idx]

            if ep % 20 >= 17:
                next_obs, reward, done = env.step(action)
            else:
                next_obs, reward, done = env.step(action, render=False)
            total_reward += reward

            # =========================
            # PHASE LOGIC
            # =========================
            box_detected = (next_obs[:16] > 0).any()

            # FIND
            if phase == 1:
                if box_detected:
                    detect_counter += 1
                else:
                    detect_counter = 0

                if detect_counter >= 3:
                    phase = 2

            # ATTACH
            elif phase == 2:
                if reward >= 50:
                    phase = 3

            # PUSH
            elif phase == 3:
                if reward >= 1500:
                    success_total += 1

            next_ext = add_feature(next_obs)
            next_norm = next_ext / (np.linalg.norm(next_ext) + 1e-8)

            buf.append((obs_norm, action_idx, reward, next_norm, done))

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

        if ep % 20 == 0:
            t1.load_state_dict(q1.state_dict())
            t2.load_state_dict(q2.state_dict())
            t3.load_state_dict(q3.state_dict())

        elapsed = time.time() - start_time

        print(
            f"Ep {ep} | Reward {total_reward:.1f} | Steps {step} | Success {success_total} | Time {elapsed:.1f}s"
        )

    torch.save({
        "q1": q1.state_dict(),
        "q2": q2.state_dict(),
        "q3": q3.state_dict()
    }, "weights_walls.pth")

    print("Saved → weights_walls.pth")

# ================= MAIN =================
if __name__ == "__main__":
    train()