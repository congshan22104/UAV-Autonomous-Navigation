"""Train PPO (discrete + RNN) on DroneNavEnv."""

import argparse
import logging
import os
from argparse import Namespace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import yaml
try:
    import swanlab
except ImportError:  # pragma: no cover - runtime fallback when swanlab isn't installed
    swanlab = None

from drone_nav_rl.algos import (
    Normalization,
    PPOAgentDiscreteRNN,
    RewardScaling,
    RolloutBuffer,
)
from drone_nav_rl.envs import DroneNavEnv
from drone_nav_rl.utils import load_ppo_and_train, merge_env_config, set_seed, setup_file_logger


class _SwanLabNoop:
    """Fallback logger when SwanLab is unavailable."""

    @staticmethod
    def init(*args, **kwargs):
        logging.warning("swanlab 未安装，已自动切换为本地日志模式")
        return None

    @staticmethod
    def log(*args, **kwargs):
        return None


class _SwanLabClient:
    @staticmethod
    def init(project: str, name: str, config: dict, mode: str, _dir: str):
        try:
            return swanlab.init(project=project, name=name, config=config, mode=mode, logdir=_dir)
        except TypeError:
            try:
                return swanlab.init(project=project, experiment_name=name, config=config, mode=mode, logdir=_dir)
            except TypeError:
                return swanlab.init(project=project, experiment_name=name, config=config, mode=mode)

    @staticmethod
    def log(data: dict, step: int):
        try:
            swanlab.log(data, step=step)
        except TypeError:
            swanlab.log(data)


class Trainer:
    def __init__(self, args: Namespace, env_config: dict, seed: int):
        self.args = args
        self.seed = seed

        algo_name = getattr(args, "algo_name", "ppo_discrete_rnn")
        time_str = datetime.now().strftime("%m%d_%H%M%S")
        run_name = f"{algo_name}_s{seed}_{time_str}"

        log_root = getattr(args, "log_root", "logs")
        self.log_dir = os.path.join(log_root, run_name)
        self.ckpt_dir = os.path.join(self.log_dir, "checkpoints")
        self.config_dir_out = os.path.join(self.log_dir, "config")

        for directory in [self.log_dir, self.ckpt_dir, self.config_dir_out]:
            os.makedirs(directory, exist_ok=True)

        setup_file_logger(Path(self.log_dir), "train.log")
        self.start_time = datetime.now().isoformat(timespec="seconds")
        logging.info("日志目录: %s", self.log_dir)
        logging.info("计算设备: %s", args.device)
        logging.info("训练开始时间: %s", self.start_time)

        merged_cfg = {
            "run": {
                "run_name": run_name,
                "seed": seed,
                "device": args.device,
                "start_time": self.start_time,
            },
            "args": vars(args),
            "env": env_config,
        }
        merged_cfg_path = os.path.join(self.config_dir_out, "config_merged.yaml")
        with open(merged_cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(merged_cfg, f, allow_unicode=True, sort_keys=False)
        logging.info("参数已保存: %s", merged_cfg_path)

        swanlab_enabled = bool(getattr(args, "swanlab_enabled", True))
        if not swanlab_enabled:
            logging.info("SwanLab 已关闭（swanlab_enabled=false）")
        tracker = _SwanLabClient if (swanlab_enabled and swanlab is not None) else _SwanLabNoop
        tracker.init(
            project=getattr(args, "swanlab_project", "drone_navigation"),
            name=run_name,
            config={**vars(args), **env_config},
            _dir=self.log_dir,
            mode=getattr(args, "swanlab_mode", "online"),
        )
        self.tracker = tracker

        logging.info("[阶段] 初始化环境与智能体 ...")
        self.env = DroneNavEnv(env_config)
        set_seed(seed)
        self.env.action_space.seed(seed)

        self.args.state_dim = self.env.observation_space.shape[0]
        self.args.action_dim = self.env.action_space.n
        self.args.episode_limit = self.env._max_episode_steps

        self.replay_buffer = RolloutBuffer(args)
        self.agent = PPOAgentDiscreteRNN(args)

        self.evaluate_rewards = []
        self.total_steps = 0

        if self.args.use_state_norm:
            logging.info("------use state normalization------")
            self.state_norm = Normalization(shape=args.state_dim)
        else:
            self.state_norm = None
        if self.args.use_reward_scaling:
            logging.info("------use reward scaling------")
            self.reward_scaling = RewardScaling(shape=1, gamma=self.args.gamma)
        else:
            self.reward_scaling = None
        self.curriculum_buildings = list(getattr(self.args, "curriculum_buildings", [50, 80, 100]))
        self._last_curriculum_stage = None
        self._saved_stage_tags = set()
        self.stage_ckpt_interval_steps = int(
            getattr(self.args, "stage_ckpt_interval_steps", max(1, int(self.args.max_train_steps // 10)))
        )
        self._next_stage_ckpt_step = self.stage_ckpt_interval_steps

    def _save_checkpoint(self, step: int):
        """Save actor weights as ckpt_step_{step:08d}.pth."""
        ckpt_path = os.path.join(self.ckpt_dir, f"ckpt_step_{step:08d}.pth")
        torch.save({"ac": self.agent.ac.state_dict(), "step": int(step)}, ckpt_path)
        logging.info("[CHECKPOINT] Saved model to %s", ckpt_path)

    def _update_city_curriculum(self):
        if self.env.env_params.get("scene", {}).get("type") != "city":
            return
        schedule = self.curriculum_buildings if self.curriculum_buildings else [50, 80, 100]
        progress = min(0.999999, self.total_steps / max(1, self.args.max_train_steps))
        stage_idx = min(int(progress * len(schedule)), len(schedule) - 1)
        target_buildings = int(schedule[stage_idx])
        city_cfg = self.env.env_params.get("scene", {}).get("city", {})
        if city_cfg.get("num_buildings") != target_buildings:
            city_cfg["num_buildings"] = target_buildings
            self.env.sim.city_cfg["num_buildings"] = target_buildings
        if self._last_curriculum_stage != stage_idx:
            self._last_curriculum_stage = stage_idx
            logging.info(
                "[课程训练] stage=%d/%d, steps=%d, num_buildings=%d",
                stage_idx + 1,
                len(schedule),
                self.total_steps,
                target_buildings,
            )
            self.tracker.log(
                {
                    "curriculum/stage": stage_idx + 1,
                    "curriculum/num_buildings": target_buildings,
                },
                step=self.total_steps,
            )
            stage_tag = f"stage_{stage_idx + 1}_steps_{self.total_steps}"
            if stage_tag not in self._saved_stage_tags:
                self._save_checkpoint(self.total_steps)
                self._saved_stage_tags.add(stage_tag)

    def run(self):
        evaluate_num = 0
        episode_total_count = 0
        episode_success_count = 0
        episode_collision_count = 0
        episode_other_count = 0

        while self.total_steps < self.args.max_train_steps:
            if episode_total_count == 0:
                logging.info("[阶段] 进入主训练循环")
            self._update_city_curriculum()
            infos, episode_steps = self.run_episode()

            episode_total_count += 1
            if infos.get("arrival", False):
                episode_success_count += 1
            elif infos.get("collision", False):
                episode_collision_count += 1
            else:
                episode_other_count += 1

            success_rate = episode_success_count / episode_total_count if episode_total_count > 0 else 0.0
            collision_rate = episode_collision_count / episode_total_count if episode_total_count > 0 else 0.0
            if episode_total_count % 10 == 0:
                logging.info(
                    "[阶段-%d] episodes=%d, steps=%d, success_rate=%.3f, collision_rate=%.3f",
                    evaluate_num,
                    episode_total_count,
                    self.total_steps,
                    success_rate,
                    collision_rate,
                )

            self.tracker.log(
                {
                    "train/success_rate": success_rate,
                    "train/collision_rate": collision_rate,
                },
                step=self.total_steps,
            )

            for key, value in infos.items():
                if key.startswith("episode/"):
                    comp = key.split("/")[1]
                    self.tracker.log({f"train/{comp}": value}, step=self.total_steps)

            self.total_steps += episode_steps

            # 阶段性保存：按训练步数区间保存 ckpt_step_{step:08d}.pth
            while self.total_steps >= self._next_stage_ckpt_step:
                self._save_checkpoint(self._next_stage_ckpt_step)
                self._next_stage_ckpt_step += self.stage_ckpt_interval_steps

            if self.replay_buffer.episode_num == self.args.batch_size:
                logging.info("[阶段] 收集到一个 batch，开始 PPO 更新")
                metrics = self.agent.train(self.replay_buffer, self.total_steps)
                self.replay_buffer.reset_buffer()

                self.tracker.log(metrics, step=self.total_steps)
                evaluate_num += 1
                eval_metrics = self.evaluate_policy()
                self.tracker.log(eval_metrics, step=self.total_steps)
                logging.info(
                    "[评测-%d] steps=%d, avg_reward=%.3f, success=%.3f, collision=%.3f",
                    evaluate_num,
                    self.total_steps,
                    eval_metrics["test/average_reward"],
                    eval_metrics["test/success_rate"],
                    eval_metrics["test/collision_rate"],
                )
                if evaluate_num % self.args.save_freq == 0:
                    self._save_checkpoint(self.total_steps)

        self._save_checkpoint(self.total_steps)
        logging.info("[阶段] 训练结束，进行最终评测")

        evaluate_num += 1
        eval_metrics = self.evaluate_policy()
        self.tracker.log(eval_metrics, step=self.total_steps)
        self.env.close()

    def run_episode(self):
        s = self.env.reset()
        if self.reward_scaling is not None:
            self.reward_scaling.reset()
        self.agent.reset_rnn_hidden()
        for episode_step in range(self.args.episode_limit):
            if self.state_norm is not None:
                s = self.state_norm(s)
            a, a_logprob = self.agent.choose_action(s, evaluate=False)
            v = self.agent.get_value(s)
            s_, r, done, infos = self.env.step(a)

            if done and episode_step + 1 != self.args.episode_limit:
                dw = True
            else:
                dw = False
            if self.reward_scaling is not None:
                r = self.reward_scaling(r)
            self.replay_buffer.store_transition(episode_step, s, v, a, a_logprob, r, dw)
            s = s_
            if done:
                break

        if self.state_norm is not None:
            s = self.state_norm(s)
        v = self.agent.get_value(s)
        self.replay_buffer.store_last_value(episode_step + 1, v)

        return infos, episode_step + 1

    def evaluate_policy(self):
        times = self.args.evaluate_times
        total_reward = 0
        success_count = 0
        collision_count = 0
        timeout_count = 0
        for _ in range(times):
            episode_reward, done = 0, False
            s = self.env.reset()
            self.agent.reset_rnn_hidden()
            while not done:
                if self.state_norm is not None:
                    s = self.state_norm(s, update=False)
                a, _ = self.agent.choose_action(s, evaluate=True)
                s_, r, done, infos = self.env.step(a)
                episode_reward += r
                s = s_
            if infos.get("arrival", False):
                success_count += 1
            if infos.get("collision", False):
                collision_count += 1
            if infos.get("timeout", False):
                timeout_count += 1
            total_reward += episode_reward

        return {
            "test/average_reward": total_reward / times,
            "test/success_rate": success_count / times,
            "test/collision_rate": collision_count / times,
        }


def _resolve_training_device(preferred: str) -> str:
    """Use CUDA when requested and available; otherwise CPU with a clear log."""
    if preferred.startswith("cuda"):
        if not torch.cuda.is_available():
            logging.warning("device=%s 但当前环境不可用 CUDA，已改用 cpu", preferred)
            return "cpu"
        return preferred
    return preferred


def _build_args(ppo_cfg: dict, train_cfg: dict, cli: argparse.Namespace) -> Namespace:
    merged = {**ppo_cfg, **train_cfg}
    raw_device = cli.device or merged.get("device") or ("cuda:0" if torch.cuda.is_available() else "cpu")
    merged["device"] = _resolve_training_device(raw_device)
    merged["swanlab_project"] = train_cfg.get("swanlab_project", train_cfg.get("wandb_project", "drone_navigation"))
    merged["swanlab_mode"] = train_cfg.get("swanlab_mode", train_cfg.get("wandb_mode", "online"))
    merged["swanlab_enabled"] = bool(train_cfg.get("swanlab_enabled", True))
    project_root = Path(__file__).resolve().parent.parent
    raw_log_root = str(train_cfg.get("log_root", "logs"))
    log_root_path = Path(raw_log_root).expanduser()
    if not log_root_path.is_absolute():
        log_root_path = project_root / log_root_path
    merged["log_root"] = str(log_root_path)
    return Namespace(**merged)


def main():
    parser = argparse.ArgumentParser(description="Train drone navigation PPO+RNN")
    parser.add_argument(
        "--config-dir",
        type=str,
        default=None,
        help="Directory containing train.yaml, env.yaml, reward.yaml, ppo.yaml and sim_*.yaml (see train.yaml sim_profile)",
    )
    parser.add_argument("--device", type=str, default=None, help="Override ppo.yaml device, e.g. cuda:0 or cpu")
    args_cli = parser.parse_args()

    config_dir = Path(args_cli.config_dir) if args_cli.config_dir else None
    env_config = merge_env_config(config_dir)
    ppo_cfg, train_cfg = load_ppo_and_train(config_dir)

    seeds = train_cfg.get("seeds", [0])
    for seed in seeds:
        args = _build_args(ppo_cfg, train_cfg, args_cli)
        args.seed = seed
        trainer = Trainer(args, env_config, seed)
        trainer.run()


if __name__ == "__main__":
    main()
