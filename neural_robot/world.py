"""A square arena with circular obstacles and a goal."""
import numpy as np

SIZE = 100.0
GOAL_RADIUS = 5.0
START = (10.0, 10.0)


class World:
    def __init__(self, obstacles, goal):
        self.obstacles = np.asarray(obstacles, dtype=float).reshape(-1, 3)  # x, y, r
        self.goal = np.asarray(goal, dtype=float)

    @classmethod
    def random(cls, rng, n_obstacles=9):
        goal = rng.uniform([65, 65], [92, 92])
        obstacles = []
        while len(obstacles) < n_obstacles:
            x, y = rng.uniform(15, 85, size=2)
            r = rng.uniform(3, 7)
            clear_start = np.hypot(x - START[0], y - START[1]) > r + 12
            clear_goal = np.hypot(x - goal[0], y - goal[1]) > r + 10
            if clear_start and clear_goal:
                obstacles.append((x, y, r))
        return cls(obstacles, goal)

    def collides(self, x, y, radius):
        if x < radius or y < radius or x > SIZE - radius or y > SIZE - radius:
            return True
        o = self.obstacles
        return bool(np.any(np.hypot(o[:, 0] - x, o[:, 1] - y) < o[:, 2] + radius))

    def ray_distance(self, x, y, angle, max_range):
        """Distance from (x, y) along `angle` to the nearest wall or obstacle."""
        dx, dy = np.cos(angle), np.sin(angle)
        best = max_range
        # Walls
        for pos, d in ((x, dx), (y, dy)):
            if d > 1e-9:
                best = min(best, (SIZE - pos) / d)
            elif d < -1e-9:
                best = min(best, -pos / d)
        # Circles: solve |p + t*d - c| = r for the smallest t >= 0
        ox, oy = self.obstacles[:, 0] - x, self.obstacles[:, 1] - y
        along = ox * dx + oy * dy
        disc = self.obstacles[:, 2] ** 2 - (ox ** 2 + oy ** 2 - along ** 2)
        hit = (disc >= 0) & (along > 0)
        if hit.any():
            best = min(best, float(np.min(along[hit] - np.sqrt(disc[hit]))))
        return max(best, 0.0)
