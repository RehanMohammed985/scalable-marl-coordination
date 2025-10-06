import torch
import torch.nn as nn
import torch.nn.functional as F

class MessagePassing(nn.Module):
    '''
    Simple message passing: each agent has node features; messages are sum of neighbors' transformed features.
    Adjacency is provided as an (N,N) matrix.
    '''
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.msg_lin = nn.Linear(in_dim, hidden_dim)
        self.update_lin = nn.Linear(in_dim+hidden_dim, hidden_dim)

    def forward(self, x, adj):
        # x: (N, in_dim)
        m = self.msg_lin(x)  # (N, hidden_dim)
        # compute m_neighbors = adj @ m
        m_n = torch.matmul(adj, m)
        u = torch.cat([x, m_n], dim=-1)
        out = F.relu(self.update_lin(u))
        return out

class RoleAssigner(nn.Module):
    '''
    Lightweight dynamic role assignment: predicts a soft role distribution per agent from its features.
    '''
    def __init__(self, in_dim, n_roles=3):
        super().__init__()
        self.lin = nn.Linear(in_dim, n_roles)

    def forward(self, x):
        # x: (N, in_dim)
        logits = self.lin(x)
        return torch.softmax(logits, dim=-1)  # (N, n_roles)

class GNNPolicy(nn.Module):
    def __init__(self, obs_dim, hidden_dim=64, n_roles=3, action_dim=6):
        super().__init__()
        self.obs_enc = nn.Linear(obs_dim, hidden_dim)
        self.msg = MessagePassing(hidden_dim, hidden_dim)
        self.role = RoleAssigner(hidden_dim, n_roles)
        self.head = nn.Linear(hidden_dim, action_dim)

    def forward(self, obs, adj):
        '''
        obs: (N, obs_dim) tensor
        adj: (N, N) tensor (0/1)
        returns: action logits per agent (N, action_dim), roles (N, n_roles)
        '''
        h = torch.relu(self.obs_enc(obs))
        h = self.msg(h, adj)
        roles = self.role(h)
        logits = self.head(h)
        return logits, roles
