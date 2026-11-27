"""Neuroevolution: improve network weights with a genetic algorithm."""
import numpy as np

from .simulation import run_episode
from .world import World


def evaluate(network, params, worlds):
    return float(np.mean([run_episode(network, params, w).fitness for w in worlds]))


def success_rate(network, params, worlds):
    return float(np.mean([run_episode(network, params, w).reached for w in worlds]))


def train(network, generations=100, population=120, elite=12, mutation=0.25,
          maps_per_generation=8, seed=1, verbose=True):
    """Return (best_params, history).

    Fresh random maps every generation stop the robot memorising one layout.
    The champion is chosen on a fixed validation set separate from training.
    """
    rng = np.random.default_rng(seed)
    validation = [World.random(np.random.default_rng(10_000 + i)) for i in range(40)]
    pop = rng.normal(0, 1, size=(population, network.n_params))
    champion, champion_score, history = pop[0].copy(), -np.inf, []

    for gen in range(1, generations + 1):
        worlds = [World.random(rng) for _ in range(maps_per_generation)]
        scores = np.array([evaluate(network, p, worlds) for p in pop])
        order = np.argsort(scores)[::-1]
        parents = pop[order[:elite * 2]]

        rate = success_rate(network, pop[order[0]], validation)
        score = evaluate(network, pop[order[0]], validation)
        if score > champion_score:
            champion, champion_score = pop[order[0]].copy(), score
        history.append((gen, float(scores[order[0]]), float(scores.mean()), rate))
        if verbose:
            print(f"gen {gen:3d}  best {scores[order[0]]:.3f}  "
                  f"mean {scores.mean():.3f}  validation success {rate:.0%}", flush=True)

        children = [p.copy() for p in pop[order[:elite]]]
        sigma = mutation * max(0.2, 1 - gen / generations)
        while len(children) < population:
            a, b = parents[rng.integers(len(parents), size=2)]
            child = np.where(rng.random(a.size) < 0.5, a, b)
            mask = rng.random(a.size) < 0.2
            child = child + mask * rng.normal(0, sigma * 2, a.size) + rng.normal(0, sigma * 0.1, a.size)
            children.append(child)
        pop = np.array(children)

    return champion, history
