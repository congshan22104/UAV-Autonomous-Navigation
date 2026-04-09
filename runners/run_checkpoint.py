"""Load a saved ActorCritic checkpoint (.zip 实为 torch 保存的权重) 并评测或 GUI 回放.

训练时保存格式: torch.save({"ac": agent.ac.state_dict()}, path)
本仓库默认权重路径示例: drone_nav_rl/checkpoints/final_model.zip

用法（仓库根 /home/congshan/uav 下）::

    vglrun python -m drone_nav_rl.runners.run_checkpoint \
        --checkpoint drone_nav_rl/checkpoints/final_model.zip \
        --device cuda:0

  GUI 单局::

    vglrun python -m drone_nav_rl.runners.run_checkpoint \\
        --checkpoint drone_nav_rl/checkpoints/final_model.zip \\
        --play --device cuda:0
"""

from __future__ import annotations

import argparse
import logging
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import yaml

from drone_nav_rl.algos import Normalization, PPOAgentDiscreteRNN
from drone_nav_rl.envs import DroneNavEnv
from drone_nav_rl.utils import load_ppo_and_train, merge_env_config


def _resolve_training_device(preferred: str) -> str:
    if preferred.startswith("cuda"):
        if not torch.cuda.is_available():
            logging.warning("device=%s 不可用 CUDA，已改用 cpu", preferred)
            return "cpu"
        return preferred
    return preferred


def _build_args(ppo_cfg: dict, train_cfg: dict, device: str | None) -> Namespace:
    merged = {**ppo_cfg, **train_cfg}
    raw = device or merged.get("device") or ("cuda:0" if torch.cuda.is_available() else "cpu")
    merged["device"] = _resolve_training_device(raw)
    merged["wandb_project"] = train_cfg.get("wandb_project", "drone_navigation")
    merged["wandb_mode"] = train_cfg.get("wandb_mode", "offline")
    merged["log_root"] = train_cfg.get("log_root", "logs")
    seed = train_cfg.get("seeds", [0])[0]
    merged["seed"] = seed
    return Namespace(**merged)


def _load_checkpoint(path: Path, device: str):
    # 扩展名 .zip 是 torch 2.x 默认容器，仍用 torch.load
    ckpt = torch.load(path, map_location=torch.device(device))
    if not isinstance(ckpt, dict) or "ac" not in ckpt:
        raise ValueError(f"checkpoint 格式异常，期望 dict 且含 'ac' 键: {path}")
    return ckpt


def run_eval(
    env_config: dict,
    args: Namespace,
    checkpoint_path: Path,
    num_episodes: int,
    device: str,
):
    env_config = dict(env_config)
    env_config["use_gui"] = True

    env = DroneNavEnv(env_config)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env.action_space.seed(args.seed)

    args.state_dim = env.observation_space.shape[0]
    args.action_dim = env.action_space.n
    args.episode_limit = env._max_episode_steps

    state_norm = Normalization(shape=args.state_dim) if args.use_state_norm else None
    agent = PPOAgentDiscreteRNN(args)
    ckpt = _load_checkpoint(checkpoint_path, device)
    agent.ac.load_state_dict(ckpt["ac"])
    agent.ac.eval()

    success_count = 0
    collision_count = 0
    total_reward = 0.0

    for _ in range(num_episodes):
        s = env.reset()
        done = False
        agent.reset_rnn_hidden()
        episode_reward = 0.0
        while not done:
            if state_norm is not None:
                s_in = state_norm(s, update=False)
            else:
                s_in = s
            a, _ = agent.choose_action(s_in, evaluate=True)
            s, r, done, infos = env.step(a)
            episode_reward += r

        if infos.get("arrival", False):
            success_count += 1
        if infos.get("collision", False):
            collision_count += 1
        total_reward += episode_reward

    logging.info("Success rate: %.3f", success_count / num_episodes)
    logging.info("Collision rate: %.3f", collision_count / num_episodes)
    logging.info("Avg return: %.3f", total_reward / num_episodes)


def run_play(
    env_config: dict,
    args: Namespace,
    checkpoint_path: Path,
    device: str,
):
    env_config = dict(env_config)
    env_config["use_gui"] = True

    env = DroneNavEnv(env_config)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env.action_space.seed(args.seed)

    args.state_dim = env.observation_space.shape[0]
    args.action_dim = env.action_space.n
    args.episode_limit = env._max_episode_steps

    state_norm = Normalization(shape=args.state_dim) if args.use_state_norm else None
    agent = PPOAgentDiscreteRNN(args)
    ckpt = _load_checkpoint(checkpoint_path, device)
    agent.ac.load_state_dict(ckpt["ac"])
    agent.ac.eval()

    s = env.reset()
    done = False
    agent.reset_rnn_hidden()
    while not done:
        if state_norm is not None:
            s_in = state_norm(s, update=False)
        else:
            s_in = s
        a, _ = agent.choose_action(s_in, evaluate=True)
        s, _r, done, _info = env.step(a)


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="加载 checkpoints 下的 policy 并运行")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="drone_nav_rl/checkpoints/final_model.zip",
        help="torch 保存的权重文件（训练产物 final_model.zip）",
    )
    parser.add_argument(
        "--config-dir",
        type=str,
        default=None,
        help="与训练时一致的 configs 目录；默认使用包内 configs/",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--play", action="store_true", help="GUI 单局回放")
    parser.add_argument("--episodes", type=int, default=20, help="评测局数（非 --play 时）")
    parser.add_argument(
        "--dump-env-config",
        type=str,
        default=None,
        help="可选：将合并后的 env 配置写入 YAML，便于核对与训练时是否一致",
    )
    ns = parser.parse_args()

    config_dir = Path(ns.config_dir) if ns.config_dir else None
    env_config = merge_env_config(config_dir)
    if ns.dump_env_config:
        out = Path(ns.dump_env_config)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            yaml.safe_dump(env_config, f, allow_unicode=True, sort_keys=False)
        logging.info("已写入 env 配置: %s", out)

    ppo_cfg, train_cfg = load_ppo_and_train(config_dir)
    args = _build_args(ppo_cfg, train_cfg, ns.device)
    ckpt_path = Path(ns.checkpoint).expanduser()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"找不到 checkpoint: {ckpt_path}")

    device = args.device
    if ns.play:
        run_play(env_config, args, ckpt_path, device)
    else:
        run_eval(env_config, args, ckpt_path, ns.episodes, device)


if __name__ == "__main__":
    main()
