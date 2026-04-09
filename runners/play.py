"""Roll out one episode with GUI (use_gui must be true in env config)."""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from drone_nav_rl.algos import Normalization, PPOAgentDiscreteRNN
from drone_nav_rl.envs import DroneNavEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=str)
    parser.add_argument("--device", type=str, default="cpu")
    args_ns = parser.parse_args()
    run_dir = Path(args_ns.run_dir)

    with open(run_dir / "config" / "env_config.yaml", "r", encoding="utf-8") as f:
        env_config = yaml.safe_load(f)
    env_config["use_gui"] = True

    with open(run_dir / "config" / "ppo_config.yaml", "r", encoding="utf-8") as f:
        ppo_config = yaml.safe_load(f)

    args = argparse.Namespace(**ppo_config)
    args.device = args_ns.device

    env = DroneNavEnv(env_config)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env.action_space.seed(args.seed)

    args.state_dim = env.observation_space.shape[0]
    args.action_dim = env.action_space.n
    args.episode_limit = env._max_episode_steps

    state_norm = Normalization(shape=args.state_dim) if args.use_state_norm else None
    agent = PPOAgentDiscreteRNN(args)
    ckpt = torch.load(run_dir / "models" / "final_model.zip", map_location=torch.device(args_ns.device))
    agent.ac.load_state_dict(ckpt["ac"])
    agent.ac.eval()

    s = env.reset()
    done = False
    agent.reset_rnn_hidden()
    while not done:
        if state_norm is not None:
            s = state_norm(s, update=False)
        a, _ = agent.choose_action(s, evaluate=True)
        s, _r, done, _info = env.step(a)


if __name__ == "__main__":
    main()
