"""Differential-drive style robot with distance sensors."""
import numpy as np

from .world import START

RADIUS = 2.0
SENSOR_ANGLES = np.radians([-90, -45, -20, 0, 20, 45, 90])
SENSOR_RANGE = 30.0
MAX_SPEED = 1.5
MAX_TURN = 0.25  # radians per step
N_INPUTS = len(SENSOR_ANGLES) + 3  # sensors, sin/cos of goal bearing, goal distance


class Robot:
    def __init__(self):
        self.x, self.y = START
        self.heading = np.pi / 4

    def sense(self, world):
        """Network inputs: 7 proximity readings plus where the goal is."""
        readings = [
            1.0 - world.ray_distance(self.x, self.y, self.heading + a, SENSOR_RANGE) / SENSOR_RANGE
            for a in SENSOR_ANGLES
        ]
        gx, gy = world.goal[0] - self.x, world.goal[1] - self.y
        bearing = np.arctan2(gy, gx) - self.heading
        return np.array(readings + [np.sin(bearing), np.cos(bearing),
                                    min(np.hypot(gx, gy) / 100.0, 1.0)])

    def move(self, turn, throttle):
        """turn and throttle are network outputs in [-1, 1]."""
        self.heading += turn * MAX_TURN
        speed = (throttle + 1) / 2 * MAX_SPEED
        self.x += speed * np.cos(self.heading)
        self.y += speed * np.sin(self.heading)
