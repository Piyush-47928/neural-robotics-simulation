"""Watch a trained robot:  python simulate.py --seed 8 --save run.gif"""
import argparse

import numpy as np

from neural_robot.simulation import run_episode
from neural_robot.storage import load_model
from neural_robot.world import World
from neural_robot.evolution import success_rate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="models/pretrained.json")
    ap.add_argument("--seed", type=int, default=8, help="map number")
    ap.add_argument("--save", help="write an animation (.gif) instead of opening a window")
    ap.add_argument("--benchmark", action="store_true", help="test on 500 unseen maps")
    args = ap.parse_args()

    network, params = load_model(args.model)
    if args.benchmark:
        worlds = [World.random(np.random.default_rng(50_000 + i)) for i in range(500)]
        print(f"Success on 500 unseen maps: {success_rate(network, params, worlds):.1%}")
        return

    world = World.random(np.random.default_rng(args.seed))
    result = run_episode(network, params, world)
    outcome = "reached the goal" if result.reached else "crashed" if result.crashed else "timed out"
    print(f"Map {args.seed}: robot {outcome} after {len(result.path) - 1} steps")

    from neural_robot.render import animate
    animate(world, result, args.save)


if __name__ == "__main__":
    main()
