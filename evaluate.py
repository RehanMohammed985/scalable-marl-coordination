import argparse, torch, numpy as np  # pyright: ignore[reportMissingImports]
from envs.simple_grid import SimpleMultiAgentGrid
from models.policy import GNNPolicy

def build_adj(positions, comm_radius=2.5):
    import torch  # pyright: ignore[reportMissingImports]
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
    row_sum = adj.sum(dim=1, keepdim=True)
    row_sum[row_sum==0] = 1.0
    adj = adj / row_sum
    return adj

def select_action(logits):
    probs = torch.softmax(logits, dim=-1)
    a = torch.argmax(probs, dim=-1)
    return a.cpu().numpy().tolist()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--episodes', type=int, default=20)
    args = parser.parse_args()

    env = SimpleMultiAgentGrid()
    obs_dim = len(env.reset()[0])
    policy = GNNPolicy(obs_dim)
    policy.load_state_dict(torch.load(args.checkpoint, map_location='cpu'))
    policy.eval()
    total = 0
    for ep in range(args.episodes):
        obs = env.reset()
        ep_reward = 0
        while True:
            obs_tensor = torch.from_numpy(np.stack(obs)).float()
            adj = build_adj(env.pos)
            logits, roles = policy(obs_tensor, adj)
            actions = select_action(logits)
            obs, rewards, dones, infos = env.step(actions)
            ep_reward += sum(rewards)
            if all(dones):
                break
        total += ep_reward
        print(f'Episode {ep} reward:', ep_reward)
    print('Average reward:', total / args.episodes)

if __name__ == '__main__':
    main()
