import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import time
import cv2

from obelix import OBELIX

# ================= CONFIG =================
NUM_EPISODES = 600
MAX_STEPS = 300
FAIL_THRESHOLD = 15

GAMMA = 0.95
LR = 1e-3
BATCH_SIZE = 128

LOAD_CHECKPOINT = True
CHECKPOINT_PATH = "ddqn_weights_final.pth"

STATE_DIM = 18
ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
NUM_ACTIONS = len(ACTIONS)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= HUMAN CONTROL =================
key_map = {
    ord('q'): 0,
    ord('a'): 1,
    ord('w'): 2,
    ord('d'): 3,
    ord('e'): 4
}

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

    def add(self, transition, priority=1.0):
        if len(self.buffer) < self.max_size:
            self.buffer.append(transition)
            self.priorities.append(priority)
        else:
            idx = np.random.randint(0, self.max_size)
            self.buffer[idx] = transition
            self.priorities[idx] = priority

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

# ================= LOAD =================
def load_models(path):
    checkpoint = torch.load(path, map_location=device)

    q1.load_state_dict(checkpoint["q1"])
    q2.load_state_dict(checkpoint["q2"])
    q3.load_state_dict(checkpoint["q3"])

    start_ep = checkpoint.get("episode", 0)
    success_total = checkpoint.get("success_total", 0)

    print(f"✅ Loaded checkpoint: {path}")
    return start_ep, success_total

# ================= TRAIN =================
def train():

    success_total = 0
    failure_streak = 0
    best_success = 0
    start_ep = 0

    if LOAD_CHECKPOINT:
        try:
            start_ep, success_total = load_models(CHECKPOINT_PATH)
        except:
            print("⚠️ No checkpoint found, starting fresh.")

    start_time = time.time()

    for ep in range(start_ep, NUM_EPISODES):

        # ===== RANDOM SEED =====
        seed = np.random.randint(0, 1000000)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        env = OBELIX(
            scaling_factor=5,
            arena_size=500,
            max_steps=MAX_STEPS,
            wall_obstacles=False,
            difficulty=3,
        )

        obs = env.reset()

        human_mode = (failure_streak >= FAIL_THRESHOLD)

        if human_mode:
            print(f"\n🔥 HUMAN INTERVENTION (streak={failure_streak})")

        total_reward = 0
        extra_forward_reward = 0

        phase = 1
        detect_counter = 0

        find_step = None
        attach_step = None
        push_step = None

        for step in range(MAX_STEPS):

            obs_norm = obs / (np.linalg.norm(obs) + 1e-8)

            if phase == 1:
                q, t, opt, buf = q1, t1, opt1, buf1
            elif phase == 2:
                q, t, opt, buf = q2, t2, opt2, buf2
            else:
                q, t, opt, buf = q3, t3, opt3, buf3

            human_override = False

            if human_mode:
                env.render_frame()
                cv2.waitKey(1)

                key = cv2.waitKey(0)
                while key not in key_map:
                    key = cv2.waitKey(0)

                action_idx = key_map[key]
                human_override = True
            else:
                if random.random() < 0.05:
                    action_idx = random.randint(0, NUM_ACTIONS - 1)
                else:
                    with torch.no_grad():
                        s = torch.tensor(obs_norm, dtype=torch.float32).unsqueeze(0).to(device)
                        action_idx = int(q(s).argmax(dim=1).item())

            action = ACTIONS[action_idx]

            next_obs, reward, done = env.step(action, render=(ep % 20 >= 17))

            # ===== FORWARD REWARD =====
            forward_indices = list(range(4, 12))
            box_in_front = (next_obs[forward_indices] > 0).any()

            if action == 'FW':
                if phase == 2:
                    if box_in_front:
                        reward += 10
                        extra_forward_reward += 10
                    else:
                        reward -= 2
                else:
                    reward += 10
                    extra_forward_reward += 10

            total_reward += reward
            true_reward = total_reward - extra_forward_reward

            # ===== ATTACH =====
            if env.enable_push and attach_step is None:
                attach_step = step
                phase = 3

            # ===== SUCCESS =====
            success = False
            if done and true_reward >= 1200:
                push_step = step
                success_total += 1
                success = True

            # ===== PHASE 1 =====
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

            # ===== STORE =====
            next_obs_norm = next_obs / (np.linalg.norm(next_obs) + 1e-8)
            priority = 5.0 if human_override else 1.0
            buf.add((obs_norm, action_idx, reward, next_obs_norm, done), priority)

            # ===== TRAIN =====
            if len(buf.buffer) > BATCH_SIZE:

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

                loss = ((target - q_vals) ** 2).mean()

                opt.zero_grad()
                loss.backward()
                opt.step()

                buf.update_priorities(idxs, (target - q_vals).detach().cpu().numpy())

            obs = next_obs

            if done:
                break

        # ===== UPDATE FAILURE STREAK =====
        if success:
            failure_streak = 0
        else:
            failure_streak += 1

        # ===== SAVE BEST =====
        if success_total > best_success:
            best_success = success_total
            torch.save({
                "q1": q1.state_dict(),
                "q2": q2.state_dict(),
                "q3": q3.state_dict(),
                "episode": ep,
                "success_total": success_total
            }, "best_model.pth")

        # ===== PERIODIC SAVE =====
        if ep % 100 == 0 and ep > 0:
            torch.save({
                "q1": q1.state_dict(),
                "q2": q2.state_dict(),
                "q3": q3.state_dict(),
                "episode": ep,
                "success_total": success_total
            }, f"ddqn_weights_ep{ep}.pth")

        elapsed = time.time() - start_time

        print(
            f"Ep {ep} | True {true_reward:.1f} | Total {total_reward:.1f} | "
            f"Find {find_step} | Attach {attach_step} | Push {push_step} | "
            f"Success {success_total} | Time {elapsed:.1f}s"
        )

    # ===== FINAL SAVE =====
    torch.save({
        "q1": q1.state_dict(),
        "q2": q2.state_dict(),
        "q3": q3.state_dict(),
        "episode": NUM_EPISODES,
        "success_total": success_total
    }, "ddqn_weights_final.pth")

    print("Training complete.")

# ================= RUN =================
if __name__ == "__main__":
    train()