"""Train a robot brain:  python train.py --generations 100"""
import argparse
import csv

from neural_robot.evolution import train
from neural_robot.network import NeuralNetwork
from neural_robot.storage import save_model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generations", type=int, default=100)
    ap.add_argument("--population", type=int, default=120)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="models/my_model.json")
    ap.add_argument("--history", default="models/history.csv")
    args = ap.parse_args()
    if args.generations < 1 or args.population < 24:
        ap.error("need --generations >= 1 and --population >= 24")

    network = NeuralNetwork()
    params, history = train(network, args.generations, args.population, seed=args.seed)
    save_model(args.out, network, params)
    with open(args.history, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["generation", "best_fitness", "mean_fitness", "validation_success"])
        writer.writerows(history)
    print(f"Saved model to {args.out}")


if __name__ == "__main__":
    main()
