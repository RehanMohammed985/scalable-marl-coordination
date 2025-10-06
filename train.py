import argparse, os, torch, random
import numpy as np
from envs.simple_grid import SimpleMultiAgentGrid
from models.policy import GNNPolicy
from tqdm import trange

def build_adj(positions, comm_radius=2.5):
    # positions: list of (x,y)
    N = len(positions)
    adj = torch.zeros((N,N), dtype=torch.float32)
    for i in range(N):
        xi, yi = positions[i]
        for j in range(N):
            xj, yj = positions[j]
            if i==j: continue
            d = ((xi-xj)**2 + (yi-yj)**2)**0.5
            if d <= comm_radius:
                adj[i,j] = 1.0
    # normalize rows
    row_sum = adj.sum(dim=1, keepdim=True)
    row_sum[row_sum==0] = 1.0
    adj = adj / row_sum
    return adj

def select_action(logits):
    probs = torch.softmax(logits, dim=-1)
    m = torch.distributions.Categorical(probs)
    a = m.sample()
    logp = m.log_prob(a)
    return a.cpu().numpy().tolist(), logp.sum()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=500)
    parser.add_argument('--grid-size', type=int, default=6)
    parser.add_argument('--n-agents', type=int, default=3)
    parser.add_argument('--save-dir', type=str, default='checkpoints')
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    env = SimpleMultiAgentGrid(grid_size=args.grid_size, n_agents=args.n_agents, max_steps=50, seed=0)
    obs_dim = len(env.reset()[0])
    policy = GNNPolicy(obs_dim, hidden_dim=64, n_roles=3, action_dim=6)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)

    for ep in trange(args.episodes):
        obs = env.reset()
        ep_rewards = []
        logps = []
        done = False
        while True:
            obs_tensor = torch.from_numpy(np.stack(obs)).float()  # (N, obs_dim)
            positions = env.pos
            adj = build_adj(positions, comm_radius=2.5)
            logits, roles = policy(obs_tensor, adj)
            actions, logp = select_action(logits)
            next_obs, rewards, dones, infos = env.step(actions)
            obs = next_obs
            ep_rewards.append(sum(rewards))
            logps.append(logp)
            if all(dones):
                break
        # simple policy gradient: reward-to-go baseline
        R = sum(ep_rewards)
        loss = 0
        # maximize expected return => minimize -logp * R
        loss = -torch.stack(logps).sum() * R
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (ep+1) % 50 == 0:
            torch.save(policy.state_dict(), os.path.join(args.save_dir, f'ep{ep+1}.pt'))
    torch.save(policy.state_dict(), os.path.join(args.save_dir, 'last.pt'))
    print('Training complete. Checkpoints saved to', args.save_dir)

if __name__ == '__main__':
    main()
