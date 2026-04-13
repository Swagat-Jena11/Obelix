import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
import time
from collections import deque
from obelix import OBELIX

# =====================
# DEVICE
# =====================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# =====================
# ACTIONS
# =====================

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
N_ACTIONS = 5

# =====================
# HYPERPARAMETERS
# =====================

GAMMA = 0.9995
EPSILON = 1.0
EPS_MIN = 0.05
EPS_DECAY = 0.991

BATCH_SIZE = 64
NORMAL_BUFFER_SIZE = 60000
SUCCESS_BUFFER_SIZE = 20000
LEARN_START = 3000

TARGET_UPDATE = 100

ACTION_REPEAT = 2 
MAX_EPISODES = 3000
MAX_STEPS = 400

SUCCESS_SAMPLE_PROB = 0.45

# =====================
# ENV
# =====================

env = OBELIX(
    scaling_factor=5,
    arena_size=500,
    max_steps=MAX_STEPS,
    wall_obstacles=False,
    difficulty=2,
)

# =====================
# NETWORK
# =====================

class QNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(18,128),
            nn.ReLU(),
            nn.Linear(128,128),
            nn.ReLU(),
            nn.Linear(128,N_ACTIONS)
        )

    def forward(self,x):
        return self.net(x)

q = QNet().to(device)
target = QNet().to(device)
target.load_state_dict(q.state_dict())

opt = optim.Adam(q.parameters(), lr=1e-3)

# =====================
# BUFFERS
# =====================

normal_buffer = deque(maxlen=NORMAL_BUFFER_SIZE)
success_buffer = deque(maxlen=SUCCESS_BUFFER_SIZE)

# =====================
# TRAINING LOOP
# =====================

try:

    for ep in range(1, MAX_EPISODES+1):

        start_time = time.time()

        obs = env.reset()
        done = False
        ep_reward = 0
        success = False

        episode_memory = []

        while not done:

            # epsilon greedy
            if random.random() < EPSILON:
                action_idx = random.randint(0,4)
            else:
                with torch.no_grad():
                    qs = q(torch.tensor(obs,dtype=torch.float32,device=device))
                    action_idx = int(torch.argmax(qs))

            action = ACTIONS[action_idx]

            # action persistence
            for _ in range(ACTION_REPEAT):

                next_obs, reward, done = env.step(action, render=False)

                episode_memory.append((obs, action_idx, reward, next_obs, done))

                obs = next_obs
                ep_reward += reward

                if reward > 1500:
                    success = True

                if done:
                    break

            # =====================
            # LEARNING
            # =====================

            if len(normal_buffer) > LEARN_START:

                use_success = False

                if len(success_buffer) > BATCH_SIZE and random.random() < SUCCESS_SAMPLE_PROB:
                    batch = random.sample(success_buffer, BATCH_SIZE)
                    use_success = True
                else:
                    batch = random.sample(normal_buffer, BATCH_SIZE)

                #if use_success:
                #    print("Used Success Sample")

                s,a,r,ns,d = zip(*batch)

                s = torch.from_numpy(np.array(s,dtype=np.float32)).to(device)
                ns = torch.from_numpy(np.array(ns,dtype=np.float32)).to(device)

                a = torch.tensor(a).to(device)
                r = torch.tensor(r,dtype=torch.float32).to(device)
                d = torch.tensor(d,dtype=torch.float32).to(device)

                q_vals = q(s).gather(1,a.unsqueeze(1)).squeeze()

                with torch.no_grad():
                    next_q = target(ns).max(1)[0]
                    target_val = r + GAMMA * next_q * (1-d)

                loss = nn.functional.mse_loss(q_vals, target_val)

                opt.zero_grad()
                loss.backward()
                opt.step()

        # =====================
        # COMMIT TRAJECTORY
        # =====================

        if ep_reward > 1500:
            success_buffer.extend(episode_memory)

        elif ep_reward > -400:
            normal_buffer.extend(episode_memory)

        # =====================
        # EPSILON DECAY
        # =====================

        EPSILON = max(EPS_MIN, EPSILON * EPS_DECAY)

        # =====================
        # TARGET UPDATE
        # =====================

        if ep % TARGET_UPDATE == 0:
            target.load_state_dict(q.state_dict())

        # =====================
        # CHECKPOINT
        # =====================

        if ep % 500 == 0:
            torch.save(q.state_dict(), f"weights_ep{ep}.pth")
            print(f"✅ Checkpoint saved at episode {ep}")

        # =====================
        # LOGGING
        # =====================

        ep_time = time.time() - start_time

        print(
            f"Episode {ep} | Reward {ep_reward:.2f} | Success {success} | "
            f"Eps {EPSILON:.3f} | NormalBuf {len(normal_buffer)} | "
            f"SuccessBuf {len(success_buffer)} | Time {ep_time:.2f}s"
        )

except Exception as e:

    torch.save(q.state_dict(), "weights_crash_save.pth")
    print("🔥 Exception occurred — emergency weights saved.")
    raise e

# =====================
# FINAL SAVE
# =====================

torch.save(q.state_dict(), "weights_final.pth")
print("✅ Training complete. Final weights saved.")