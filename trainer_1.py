import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
from obelix import OBELIX

# ================= CONFIG =================
STATE_DIM = 18
ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
NUM_ACTIONS = len(ACTIONS)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

env = OBELIX(
    scaling_factor=5,
    arena_size=500,
    max_steps=400,
    wall_obstacles=False,
    difficulty=2,
)

# ================= NETWORK =================
def make_net():
    return nn.Sequential(
        nn.Linear(STATE_DIM, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, NUM_ACTIONS),
    ).to(device)

def act(q, obs, eps):
    if random.random() < eps:
        return random.randint(0, NUM_ACTIONS - 1)
    with torch.no_grad():
        s = torch.tensor(obs, dtype=torch.float32).to(device)
        return int(q(s).argmax().item())

# ================= TRAIN FINDER =================
def train_finder():

    q1, t1 = make_net(), make_net()
    t1.load_state_dict(q1.state_dict())
    opt = optim.Adam(q1.parameters(), lr=1e-3)
    buf = deque(maxlen=50000)

    for ep in range(1000):

        obs = env.reset()
        total_reward = 0

        for step in range(400):

            obs_norm = obs / (np.linalg.norm(obs) + 1e-8)

            eps = max(0.05, 1.0 - ep / 500)
            action_idx = act(q1, obs_norm, eps)
            action = ACTIONS[action_idx]

            next_obs, reward, done = env.step(action, render=False)

            box_detected = (next_obs[:16] > 0).any()

            if box_detected:
                reward += 5
                done = True

            next_obs_norm = next_obs / (np.linalg.norm(next_obs) + 1e-8)

            buf.append((obs_norm, action_idx, reward, next_obs_norm, done))
            total_reward += reward

            obs = next_obs

            if len(buf) > 128:
                s,a,r,ns,d = zip(*random.sample(buf,128))

                s = torch.from_numpy(np.array(s, dtype=np.float32)).to(device)
                a = torch.from_numpy(np.array(a, dtype=np.int64)).to(device)
                r = torch.from_numpy(np.array(r, dtype=np.float32)).to(device)
                ns = torch.from_numpy(np.array(ns, dtype=np.float32)).to(device)
                d = torch.from_numpy(np.array(d, dtype=np.float32)).to(device)

                qv = q1(s).gather(1, a.unsqueeze(1)).squeeze()
                with torch.no_grad():
                    target = r + 0.995 * t1(ns).max(1)[0] * (1-d)

                loss = nn.MSELoss()(qv, target)

                opt.zero_grad()
                loss.backward()
                opt.step()

            if done:
                break

        if ep % 20 == 0:
            t1.load_state_dict(q1.state_dict())

        print(f"[FINDER] Ep {ep} | Reward {total_reward:.1f} | Steps {step}")

    torch.save(q1.state_dict(), "q1.pth")


# ================= TRAIN ATTACH =================
def train_attach():

    q1 = make_net()
    q1.load_state_dict(torch.load("q1.pth"))
    q1.eval()

    q2, t2 = make_net(), make_net()
    t2.load_state_dict(q2.state_dict())
    opt = optim.Adam(q2.parameters(), lr=1e-3)
    buf = deque(maxlen=50000)

    for ep in range(1000):

        obs = env.reset()
        phase = 1
        total_reward = 0
        attach_step = None

        for step in range(300):

            obs_norm = obs / (np.linalg.norm(obs) + 1e-8)

            if phase == 1:
                action_idx = act(q1, obs_norm, eps=0.0)
            else:
                action_idx = act(q2, obs_norm, eps=0.5)

            action = ACTIONS[action_idx]
            next_obs, reward, done = env.step(action, render=False)

            total_reward += reward

            box_detected = (next_obs[:16] > 0).any()

            if phase == 1 and box_detected:
                phase = 2

            if phase == 2 and reward >= 50:
                attach_step = step
                done = True

            next_obs_norm = next_obs / (np.linalg.norm(next_obs) + 1e-8)

            if phase == 2:
                buf.append((obs_norm, action_idx, reward, next_obs_norm, done))

            obs = next_obs

            if len(buf) > 128:
                s,a,r,ns,d = zip(*random.sample(buf,128))

                s = torch.from_numpy(np.array(s, dtype=np.float32)).to(device)
                a = torch.from_numpy(np.array(a, dtype=np.int64)).to(device)
                r = torch.from_numpy(np.array(r, dtype=np.float32)).to(device)
                ns = torch.from_numpy(np.array(ns, dtype=np.float32)).to(device)
                d = torch.from_numpy(np.array(d, dtype=np.float32)).to(device)

                qv = q2(s).gather(1, a.unsqueeze(1)).squeeze()
                with torch.no_grad():
                    target = r + 0.995 * t2(ns).max(1)[0] * (1-d)

                loss = nn.MSELoss()(qv, target)

                opt.zero_grad()
                loss.backward()
                opt.step()

            if done:
                break

        if ep % 20 == 0:
            t2.load_state_dict(q2.state_dict())

        print(f"[ATTACH] Ep {ep} | Reward {total_reward:.1f} | Steps {step} | AttachStep {attach_step}")

    torch.save(q2.state_dict(), "q2.pth")


# ================= TRAIN PUSH =================
def train_push():

    q1 = make_net(); q1.load_state_dict(torch.load("q1.pth")); q1.eval()
    q2 = make_net(); q2.load_state_dict(torch.load("q2.pth")); q2.eval()

    q3, t3 = make_net(), make_net()
    t3.load_state_dict(q3.state_dict())
    opt = optim.Adam(q3.parameters(), lr=1e-3)
    buf = deque(maxlen=50000)

    for ep in range(1700):

        obs = env.reset()
        phase = 1
        total_reward = 0
        push_step = None

        for step in range(300):

            obs_norm = obs / (np.linalg.norm(obs) + 1e-8)

            if phase == 1:
                action_idx = act(q1, obs_norm, eps=0.0)
            elif phase == 2:
                action_idx = act(q2, obs_norm, eps=0.0)
            else:
                action_idx = act(q3, obs_norm, eps=0.5)

            action = ACTIONS[action_idx]
            next_obs, reward, done = env.step(action, render=False)

            total_reward += reward

            box_detected = (next_obs[:16] > 0).any()

            if phase == 1 and box_detected:
                phase = 2

            if phase == 2 and reward >= 50:
                phase = 3

            if phase == 3 and reward >= 2000:
                push_step = step
                done = True

            next_obs_norm = next_obs / (np.linalg.norm(next_obs) + 1e-8)

            if phase == 3:
                buf.append((obs_norm, action_idx, reward, next_obs_norm, done))

            obs = next_obs

            if len(buf) > 128:
                s,a,r,ns,d = zip(*random.sample(buf,128))

                s = torch.from_numpy(np.array(s, dtype=np.float32)).to(device)
                a = torch.from_numpy(np.array(a, dtype=np.int64)).to(device)
                r = torch.from_numpy(np.array(r, dtype=np.float32)).to(device)
                ns = torch.from_numpy(np.array(ns, dtype=np.float32)).to(device)
                d = torch.from_numpy(np.array(d, dtype=np.float32)).to(device)

                qv = q3(s).gather(1, a.unsqueeze(1)).squeeze()
                with torch.no_grad():
                    target = r + 0.995 * t3(ns).max(1)[0] * (1-d)

                loss = nn.MSELoss()(qv, target)

                opt.zero_grad()
                loss.backward()
                opt.step()

            if done:
                break

        if ep % 20 == 0:
            t3.load_state_dict(q3.state_dict())

        print(f"[PUSH] Ep {ep} | Reward {total_reward:.1f} | Steps {step} | PushStep {push_step}")

    torch.save(q3.state_dict(), "q3.pth")


# ================= MAIN =================
if __name__ == "__main__":
    train_finder()
    train_attach()
    train_push()