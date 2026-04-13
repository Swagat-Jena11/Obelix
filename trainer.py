import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import time
from obelix import OBELIX

# ================= CONFIG =================
NUM_EPISODES = 1000
MAX_STEPS = 400

GAMMA = 0.95
LR = 1e-3
BATCH_SIZE = 128

EPS_START = 1.0
EPS_END = 0.05

STATE_DIM = 18
ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
NUM_ACTIONS = len(ACTIONS)

FORWARD_REWARD = 10

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= MODEL =================
class DuelingNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(STATE_DIM, 128),
            nn.ReLU(),
        )
        self.value = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        self.advantage = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, NUM_ACTIONS)
        )

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)

        f = self.feature(x)
        v = self.value(f)
        a = self.advantage(f)

        return v + (a - a.mean(dim=1, keepdim=True))

# ================= PER =================
class PERBuffer:
    def __init__(self, size):
        self.buffer = []
        self.priorities = []
        self.max_size = size
        self.alpha = 0.6

    def add(self, transition):
        max_p = max(self.priorities, default=1.0)

        if len(self.buffer) < self.max_size:
            self.buffer.append(transition)
            self.priorities.append(max_p)
        else:
            idx = np.random.randint(0, self.max_size)
            self.buffer[idx] = transition
            self.priorities[idx] = max_p

    def sample(self, batch_size, beta=0.4):
        probs = np.array(self.priorities) ** self.alpha
        probs /= probs.sum()

        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        samples = [self.buffer[i] for i in indices]

        weights = (len(self.buffer) * probs[indices]) ** (-beta)
        weights /= weights.max()

        return samples, indices, torch.tensor(weights, dtype=torch.float32).to(device)

    def update_priorities(self, indices, td_errors):
        for i, err in zip(indices, td_errors):
            self.priorities[i] = abs(err) + 1e-5

# ================= INIT =================
def make():
    q = DuelingNet().to(device)
    t = DuelingNet().to(device)
    t.load_state_dict(q.state_dict())
    opt = optim.Adam(q.parameters(), lr=LR)
    buf = PERBuffer(50000)
    return q, t, opt, buf

q1, t1, opt1, buf1 = make()
q2, t2, opt2, buf2 = make()
q3, t3, opt3, buf3 = make()

# ================= EPSILON =================
def epsilon_schedule(ep):
    return max(EPS_END, EPS_START * np.exp(-ep / 500))

# ================= TRAIN =================
def train():

    env = OBELIX(
        scaling_factor=5,
        arena_size=500,
        max_steps=MAX_STEPS,
        wall_obstacles=False,
        difficulty=3,
    )

    start_time = time.time()
    success_total = 0

    for ep in range(NUM_EPISODES):

        obs = env.reset()
        epsilon = epsilon_schedule(ep)

        total_reward = 0
        extra_forward_reward = 0

        phase = 1
        detect_counter = 0

        find_step = None
        attach_step = None
        push_step = None

        for step in range(MAX_STEPS):

            obs_norm = obs / (np.linalg.norm(obs) + 1e-8)

            # ===== SELECT NETWORK =====
            if phase == 1:
                q, t, opt, buf = q1, t1, opt1, buf1
            elif phase == 2:
                q, t, opt, buf = q2, t2, opt2, buf2
            else:
                q, t, opt, buf = q3, t3, opt3, buf3

            # ===== ACTION =====
            if random.random() < epsilon:
                action_idx = random.randint(0, NUM_ACTIONS - 1)
            else:
                with torch.no_grad():
                    s = torch.tensor(obs_norm, dtype=torch.float32).unsqueeze(0).to(device)
                    action_idx = int(q(s).argmax(dim=1).item())

            action = ACTIONS[action_idx]

            # ===== RENDER =====
            render_flag = (ep % 20 >= 17)
            next_obs, reward, done = env.step(action, render=render_flag)

            # ===== SENSOR CHECK =====
            forward_indices = list(range(4, 12))
            box_in_front = (next_obs[forward_indices] > 0).any()

            # ===== FORWARD REWARD =====
            if action == 'FW':
                if phase == 2:
                    if box_in_front:
                        reward += FORWARD_REWARD
                        extra_forward_reward += FORWARD_REWARD
                    else:
                        reward -= 2
                else:
                    reward += FORWARD_REWARD
                    extra_forward_reward += FORWARD_REWARD

            # ===== UPDATE TOTAL =====
            total_reward += reward

            # ===== TRUE REWARD =====
            true_reward = total_reward - extra_forward_reward

            # ===== SUCCESS CHECK =====
            if true_reward >= 1000:
                push_step = step
                success_total += 1

            # ===== PHASE TRANSITIONS =====
            box_detected = (next_obs[:16] > 0).any()

            if phase == 1:
                if box_detected:
                    detect_counter += 1
                    if find_step is None:
                        find_step = step
                else:
                    detect_counter = 0

                if detect_counter >= 3:
                    phase = 2

            elif phase == 2 and attach_step is None:
                if true_reward >= 50:
                    attach_step = step
                    phase = 3

            # ===== STORE =====
            next_obs_norm = next_obs / (np.linalg.norm(next_obs) + 1e-8)
            buf.add((obs_norm, action_idx, reward, next_obs_norm, done))

            # ===== TRAIN =====
            if len(buf.buffer) > BATCH_SIZE and step % 4 == 0:

                samples, idxs, weights = buf.sample(BATCH_SIZE)

                s, a, r, ns, d = zip(*samples)

                s = torch.tensor(np.array(s, dtype=np.float32)).to(device)
                a = torch.tensor(np.array(a, dtype=np.int64)).to(device)
                r = torch.tensor(np.array(r, dtype=np.float32)).to(device)
                ns = torch.tensor(np.array(ns, dtype=np.float32)).to(device)
                d = torch.tensor(np.array(d, dtype=np.float32)).to(device)

                q_vals = q(s).gather(1, a.unsqueeze(1)).squeeze()

                with torch.no_grad():
                    next_actions = q(ns).argmax(1)
                    next_q = t(ns).gather(1, next_actions.unsqueeze(1)).squeeze()
                    target = r + GAMMA * next_q * (1 - d)

                td_error = target - q_vals
                loss = (weights * td_error.pow(2)).mean()

                opt.zero_grad()
                loss.backward()
                opt.step()

                buf.update_priorities(idxs, td_error.detach().cpu().numpy())

            obs = next_obs

            if done:
                break

        # ===== TARGET UPDATE =====
        if ep % 20 == 0:
            t1.load_state_dict(q1.state_dict())
            t2.load_state_dict(q2.state_dict())
            t3.load_state_dict(q3.state_dict())

        elapsed = time.time() - start_time

        print(
            f"Ep {ep} | True {true_reward:.1f} | Total {total_reward:.1f} | "
            f"Find {find_step} | Attach {attach_step} | Push {push_step} | "
            f"Success {success_total} | Time {elapsed:.1f}s"
        )

        # ===== SAVE =====
        if ep % 200 == 0 and ep > 0:
            torch.save({
                "q1": q1.state_dict(),
                "q2": q2.state_dict(),
                "q3": q3.state_dict(),
            }, f"ddqn_weights_ep{ep}.pth")

    torch.save({
        "q1": q1.state_dict(),
        "q2": q2.state_dict(),
        "q3": q3.state_dict(),
    }, "ddqn_weights.pth")

    print("Training complete. Models saved.")

# ================= RUN =================
if __name__ == "__main__":
    train()