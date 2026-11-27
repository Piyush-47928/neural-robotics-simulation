"""Matplotlib animation of one episode."""
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle

from .robot import RADIUS
from .world import GOAL_RADIUS, SIZE


def animate(world, result, save=None):
    fig, ax = plt.subplots(figsize=(5, 5), dpi=90)
    ax.set(xlim=(0, SIZE), ylim=(0, SIZE), aspect="equal", xticks=[], yticks=[])
    for x, y, r in world.obstacles:
        ax.add_patch(Circle((x, y), r, color="#52606d"))
    ax.add_patch(Circle(world.goal, GOAL_RADIUS, color="#2f9e6e", alpha=0.8))
    trail, = ax.plot([], [], color="#e8710a", lw=1.5)
    body = ax.add_patch(Circle(result.path[0], RADIUS, color="#1f6feb"))
    fig.tight_layout()

    def update(i):
        xs, ys = zip(*result.path[: i + 1])
        trail.set_data(xs, ys)
        body.center = result.path[i]
        return trail, body

    frames = list(range(0, len(result.path), 2)) + [len(result.path) - 1] * 12
    anim = FuncAnimation(fig, update, frames=frames, interval=50)
    if save:
        anim.save(save, writer=PillowWriter(fps=20))
        print(f"Saved {save}")
    else:
        plt.show()
    plt.close(fig)
