"""Run one episode and score it."""
from dataclasses import dataclass

import numpy as np

from .robot import RADIUS, Robot
from .world import GOAL_RADIUS

MAX_STEPS = 250


@dataclass
class Result:
    fitness: float
    reached: bool
    crashed: bool
    path: list


def run_episode(network, params, world, max_steps=MAX_STEPS):
    robot = Robot()
    path = [(robot.x, robot.y)]
    start_dist = np.hypot(*(world.goal - (robot.x, robot.y)))
    best_dist = start_dist
    reached = crashed = False
    step = 0
    for step in range(1, max_steps + 1):
        turn, throttle = network.forward(robot.sense(world), params)
        robot.move(turn, throttle)
        path.append((robot.x, robot.y))
        dist = np.hypot(world.goal[0] - robot.x, world.goal[1] - robot.y)
        best_dist = min(best_dist, dist)
        if dist < GOAL_RADIUS:
            reached = True
            break
        if world.collides(robot.x, robot.y, RADIUS):
            crashed = True
            break

    # Reward progress toward the goal; bonus for arriving quickly; penalty for crashing.
    fitness = (start_dist - best_dist) / start_dist
    if reached:
        fitness += 1.0 + (max_steps - step) / max_steps
    if crashed:
        fitness -= 0.25
    return Result(float(fitness), reached, crashed, path)
