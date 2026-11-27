# 🤖 Neural Robotic Simulation

A 2D robot that **learns to reach a goal while avoiding obstacles**. Its brain is a small neural network written from scratch in NumPy and trained with a genetic algorithm (neuroevolution), with no deep-learning framework.

![Robot navigating to the goal](assets/demo.gif)

## Features
- 7 ray-cast distance sensors plus goal direction and distance
- 10 → 8 → 2 neural network (106 parameters)
- Genetic algorithm with elitism, crossover and mutation
- Random maps each generation, so the robot can't memorise one layout
- Pretrained model included
- Interactive browser demo for GitHub Pages

## Results
The included model reached the goal on **95.8% of 500 maps** not used in training or model selection. The rest ended in a crash or timeout.

![Training curves](assets/training.png)

## Quick start
```bash
pip install -r requirements.txt

python simulate.py                     # watch the pretrained robot
python simulate.py --seed 3            # try another map
python simulate.py --benchmark         # test on 500 unseen maps
python train.py --generations 40       # train your own (several minutes)
python simulate.py --model models/my_model.json
pytest                                 # run tests
```

## How it works
| Step | What happens |
|---|---|
| Sense | Rays measure distance to walls and obstacles |
| Think | The network turns 10 inputs into steering and throttle |
| Act | The robot turns and moves forward |
| Score | Progress toward the goal, a bonus for arriving fast, a penalty for crashing |
| Evolve | The best networks are kept, mixed and mutated |

## Project structure
```
neural_robot/   world, robot, network, simulation, evolution
models/         pretrained weights and training history
docs/           browser demo (GitHub Pages)
tests/          unit tests
train.py        train a new model
simulate.py     run, animate or benchmark a model
build_web.py    put a model into the browser demo
```

## Live demo on GitHub Pages
1. Push this folder to a repository named `neural-robotic-simulation`.
2. Open **Settings → Pages**.
3. Under **Build and deployment**, choose **Deploy from a branch**, then `main` and `/docs`, and save.
4. After a minute or two the demo is at `https://YOUR-USERNAME.github.io/neural-robotic-simulation/`.

## Ideas for next steps
- Moving obstacles
- Recurrent memory to escape dead ends
- Compare the genetic algorithm with reinforcement learning

## License
MIT
