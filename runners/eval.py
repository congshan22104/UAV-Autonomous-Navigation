"""Evaluate a saved checkpoint against DroneNavEnv."""

import argparse
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from drone_nav_rl.algos import Normalization, PPOAgentDiscreteRNN
from drone_nav_rl.envs import DroneNavEnv


def run_eval(run_dir: Path, num_episodes: int = 100, device: str = "cpu"):
    run_dir = Path(run_dir)
    env_config_path = run_dir / "config" / "env_config.yaml"
    ppo_config_path = run_dir / "config" / "ppo_config.yaml"
    model_path = run_dir / "models" / "final_model.zip"

    with open(env_config_path, "r", encoding="utf-8") as f:
        env_config = yaml.safe_load(f)
    with open(ppo_config_path, "r", encoding="utf-8") as f:
        ppo_config = yaml.safe_load(f)

    args = argparse.Namespace(**ppo_config)
    args.device = device

    env = DroneNavEnv(env_config)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env.action_space.seed(args.seed)

    args.state_dim = env.observation_space.shape[0]
    args.action_dim = env.action_space.n
    args.episode_limit = env._max_episode_steps

    state_norm = Normalization(shape=args.state_dim) if args.use_state_norm else None

    agent = PPOAgentDiscreteRNN(args)
    checkpoint = torch.load(model_path, map_location=torch.device(device))
    agent.ac.load_state_dict(checkpoint["ac"])
    agent.ac.eval()

    success_count = 0
    collision_count = 0
    total_reward = 0.0
    total_planning_time = 0.0

    for _ in range(num_episodes):
        s = env.reset()
        done = False
        agent.reset_rnn_hidden()
        episode_reward = 0.0
        start_time = time.perf_counter()
        while not done:
            if state_norm is not None:
                s_in = state_norm(s, update=False)
            else:
                s_in = s
            a, _ = agent.choose_action(s_in, evaluate=True)
            s, r, done, infos = env.step(a)
            episode_reward += r
        total_planning_time += time.perf_counter() - start_time

        if infos.get("arrival", False):
            success_count += 1
        if infos.get("collision", False):
            collision_count += 1
        total_reward += episode_reward

    logging.basicConfig(level=logging.INFO)
    logging.info("Success rate: %.3f", success_count / num_episodes)
    logging.info("Collision rate: %.3f", collision_count / num_episodes)
    logging.info("Avg return: %.3f", total_reward / num_episodes)
    logging.info("Avg wall time per episode: %.3fs", total_planning_time / num_episodes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=str, help="Training run folder (contains config/ and models/)")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()
    run_eval(Path(args.run_dir), num_episodes=args.episodes, device=args.device)


if __name__ == "__main__":
    main()
