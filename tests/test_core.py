import numpy as np

from neural_robot.network import NeuralNetwork
from neural_robot.robot import N_INPUTS
from neural_robot.simulation import run_episode
from neural_robot.storage import load_model, save_model
from neural_robot.world import World


def test_network_shapes_and_range():
    net = NeuralNetwork()
    assert net.sizes[0] == N_INPUTS
    assert net.n_params == 106
    out = net.forward(np.ones(10), np.ones(net.n_params))
    assert out.shape == (2,) and np.all(np.abs(out) <= 1)


def test_ray_hits_obstacle_and_wall():
    world = World([(50, 50, 5)], goal=(90, 90))
    assert np.isclose(world.ray_distance(30, 50, 0.0, 100), 15)
    assert np.isclose(world.ray_distance(30, 20, np.pi, 100), 30)


def test_collision():
    world = World([(50, 50, 5)], goal=(90, 90))
    assert world.collides(50, 56, 2)
    assert world.collides(1, 50, 2)
    assert not world.collides(20, 20, 2)


def test_save_and_load(tmp_path):
    net = NeuralNetwork()
    params = np.linspace(-1, 1, net.n_params)
    save_model(tmp_path / "m.json", net, params)
    net2, params2 = load_model(tmp_path / "m.json")
    assert net2.sizes == net.sizes and np.allclose(params, params2, atol=1e-6)


def test_pretrained_model_navigates():
    net, params = load_model("models/pretrained.json")
    results = [run_episode(net, params, World.random(np.random.default_rng(i))) for i in range(50)]
    assert np.mean([r.reached for r in results]) > 0.6
