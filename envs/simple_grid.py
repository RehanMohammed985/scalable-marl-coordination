import numpy as np
import random

class SimpleMultiAgentGrid:
    '''
    Grid world:
    - N x N grid
    - M agents, each has a random task-location (goal)
    - Observations: agent position, local view of nearby agents (positions)
    - Actions: 0: stay, 1: up, 2: down, 3: left, 4: right, 5: perform_task
    - Reward: +1 when agent performs task at its goal; small step penalty to encourage speed.
    - Episode ends when all tasks done or max steps reached.
    '''
    def __init__(self, grid_size=6, n_agents=3, max_steps=50, obs_radius=2, seed=None):
        self.grid_size = grid_size
        self.n_agents = n_agents
        self.max_steps = max_steps
        self.obs_radius = obs_radius
        self.rng = random.Random(seed)
        self.reset()

    def reset(self):
        self.t = 0
        # agent positions
        self.pos = [ (self.rng.randrange(self.grid_size), self.rng.randrange(self.grid_size)) for _ in range(self.n_agents) ]
        # assign goals
        self.goals = [ (self.rng.randrange(self.grid_size), self.rng.randrange(self.grid_size)) for _ in range(self.n_agents) ]
        self.done_tasks = [False]*self.n_agents
        obs = self._get_obs()
        return obs

    def _get_obs(self):
        # For each agent: its own position, goal position, nearby agents (relative pos), done flags
        obs = []
        for i in range(self.n_agents):
            px, py = self.pos[i]
            gx, gy = self.goals[i]
            rel_agents = []
            for j in range(self.n_agents):
                if j==i: continue
                rx = self.pos[j][0]-px
                ry = self.pos[j][1]-py
                rel_agents.append((rx, ry, int(self.done_tasks[j])))
            # flatten to fixed size: pad with zeros
            # limit to n_agents-1 entries
            flat = [px, py, gx, gy] + sum([list(r) for r in rel_agents], [])
            # if not enough, pad
            needed = 4 + 3*(self.n_agents-1)
            while len(flat) < needed:
                flat.append(0)
            obs.append(np.array(flat, dtype=np.float32))
        return obs

    def step(self, actions):
        '''
        actions: list of int, length n_agents
        '''
        rewards = [ -0.01 for _ in range(self.n_agents) ]  # small step penalty
        infos = [{} for _ in range(self.n_agents)]
        for i,a in enumerate(actions):
            if a==0:
                pass
            else:
                x,y = self.pos[i]
                if a==1: x = max(0, x-1)
                if a==2: x = min(self.grid_size-1, x+1)
                if a==3: y = max(0, y-1)
                if a==4: y = min(self.grid_size-1, y+1)
                if a==5:
                    # perform task if at goal
                    if (x,y)==self.goals[i] and not self.done_tasks[i]:
                        rewards[i] += 1.0
                        self.done_tasks[i] = True
                self.pos[i] = (x,y)
        self.t += 1
        done = all(self.done_tasks) or (self.t >= self.max_steps)
        obs = self._get_obs()
        return obs, rewards, [done]*self.n_agents, infos

    def render(self):
        grid = [['.' for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        for idx, (gx,gy) in enumerate(self.goals):
            grid[gx][gy] = 'G'
        for idx, (x,y) in enumerate(self.pos):
            grid[x][y] = str(idx)
        for row in grid:
            print(' '.join(row))
        print('done:', self.done_tasks)
