# For this attempt, we will use PPO
# Training is divided into 3 phases, thus 3 networks
# This part is for without walls

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import time
from obelix import OBELIX

# ================= CONFIG =================
STATE_DIM = 18
ACTION_DIM = 5
MAX_STEPS = 350
NUM_EPISODES = 2000

GAMMA = 0.99
LR = 3e-4
CLIP = 0.2
EPOCHS = 4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]

# ================= NETWORK =================
class PPO(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(STATE_DIM, 128),
            nn.ReLU(),
        )
        self.actor = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, ACTION_DIM),
            nn.Softmax(dim=-1)
        )
        self.critic = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)

        f = self.shared(x)
        return self.actor(f), self.critic(f)


model = PPO().to(device)
opt = optim.Adam(model.parameters(), lr=LR)


# ================= TRAIN =================
def train():
    env = OBELIX(
        scaling_factor=5,
        arena_size=500,
        max_steps=MAX_STEPS,
        wall_obstacles=False,
        difficulty=2,
    )

    start_time = time.time()
    success_total = 0

    for ep in range(NUM_EPISODES):

        obs = env.reset()

        states = []
        actions = []
        rewards = []
        log_probs = []
        values = []
        dones = []

        total_reward = 0
        done = False

        find_step = None
        attach_step = None
        push_step = None

        for step in range(MAX_STEPS):

            obs_norm = obs / (np.linalg.norm(obs) + 1e-8)
            s = torch.tensor(obs_norm, dtype=torch.float32).to(device)

            probs, value = model(s)
            probs = probs.squeeze(0)
            value = value.squeeze(0)

            dist = torch.distributions.Categorical(probs)
            action = dist.sample()

            log_prob = dist.log_prob(action)

            render_flag = (ep % 20 >= 17)
            next_obs, reward, done = env.step(ACTIONS[action.item()], render=render_flag)

            total_reward += reward

            # ===== Track phases (for logging only) =====
            box_detected = (next_obs[:16] > 0).any()

            if find_step is None and box_detected:
                find_step = step

            if attach_step is None and reward >= 50:
                attach_step = step

            if reward >= 1500:
                push_step = step
                success_total += 1

            # ===== Store =====
            states.append(obs_norm)
            actions.append(action.item())
            rewards.append(reward)
            log_probs.append(log_prob.item())
            values.append(value.item())
            dones.append(done)

            obs = next_obs
            if done:
                break

        # ================= COMPUTE RETURNS =================
        returns = []
        G = 0

        for r, d in zip(reversed(rewards), reversed(dones)):
            if d:
                G = 0
            G = r + GAMMA * G
            returns.insert(0, G)

        # Convert to tensors (FAST + CORRECT)
        states = torch.tensor(np.array(states, dtype=np.float32)).to(device)
        actions = torch.tensor(np.array(actions, dtype=np.int64)).to(device)
        old_log_probs = torch.tensor(np.array(log_probs, dtype=np.float32)).to(device)
        returns = torch.tensor(np.array(returns, dtype=np.float32)).to(device)
        values = torch.tensor(np.array(values, dtype=np.float32)).to(device)

        advantages = returns - values

        # Normalize advantages (IMPORTANT for PPO stability)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # ================= PPO UPDATE =================
        total_loss = 0

        for _ in range(EPOCHS):

            probs, value = model(states)
            value = value.squeeze()

            dist = torch.distributions.Categorical(probs)
            new_log_probs = dist.log_prob(actions)

            ratio = (new_log_probs - old_log_probs).exp()

            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * advantages

            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = (returns - value).pow(2).mean()

            loss = actor_loss + 0.5 * critic_loss

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.item()

        avg_loss = total_loss / EPOCHS

        elapsed = time.time() - start_time

        print(
            f"Ep {ep} | Reward {total_reward:.1f} | Steps {step} | "
            f"Find {find_step} | Attach {attach_step} | Push {push_step} | "
            f"Success {success_total} | Loss {avg_loss:.4f} | Time {elapsed:.1f}s"
        )

        if ep % 100 == 0 and ep > 0:
            torch.save(model.state_dict(), f"ppo_weights_ep{ep}.pth")
            print(f"PPO weights upto episode {ep} saved to ppo_weights.pth")
    
    torch.save(model.state_dict(), "ppo_weights.pth")

    print("PPO weights saved to ppo_weights.pth")


# ================= MAIN =================
if __name__ == "__main__":
    train()