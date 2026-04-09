"""Load split YAML configs into structures expected by env and trainer."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml


def infer_scene_type(scene: Dict[str, Any]) -> str:
    """
    当 sim 配置未写 scene.type 时，由结构推断（避免与文件名重复维护）：
    map.building_path → real；city.dynamic_obstacles.enabled → city_dynamic；有 city → city；否则 random。
    仍可在 YAML 中显式写 scene.type 覆盖推断。
    """
    if scene.get("type"):
        return str(scene["type"]).strip()
    if scene.get("map", {}).get("building_path"):
        return "real"
    city = scene.get("city")
    if city:
        dyn = city.get("dynamic_obstacles") or {}
        if bool(dyn.get("enabled")):
            return "city_dynamic"
        return "city"
    return "random"


def package_config_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "configs"


def load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def merge_env_config(config_dir: Optional[Path] = None, sim_profile_override: Optional[str] = None) -> Dict[str, Any]:
    """
    Build the flat dict expected by `DroneNavEnv` and legacy helpers:
    - sim：由 train.yaml 的 `sim_profile` 选择具体文件（如 sim_city.yaml / sim_real.yaml / 自定义 sim_*.yaml），
      文件不存在则抛出 FileNotFoundError。场景与无人机参数只在所选 sim 文件里配置。
    - env.yaml、reward.yaml 叠在 sim 之上；train.yaml 仅合并 rollout 等，不含 scene/drone。
    """
    base = config_dir or package_config_dir()
    train_cfg = load_yaml(base / "train.yaml")
    profile_raw = sim_profile_override if sim_profile_override is not None else train_cfg.get("sim_profile", "city")
    profile_raw_s = str(profile_raw).strip()
    profile_lower = profile_raw_s.lower()
    profile_files = {"city": "sim_city.yaml", "real": "sim_real.yaml", "city_dynamic": "sim_city_dynamic.yaml"}
    if profile_lower.endswith(".yaml"):
        sim_path = base / Path(profile_raw_s).name
    else:
        sim_name = profile_files.get(profile_lower, "sim_city.yaml")
        sim_path = base / sim_name
    if not sim_path.is_file():
        raise FileNotFoundError(
            f"仿真配置不存在: {sim_path}（train.yaml 的 sim_profile 当前为 {profile_raw_s!r}）。"
            "请修正文件名或在该目录下添加对应 sim_*.yaml。"
        )
    sim_cfg = load_yaml(sim_path)
    env_cfg = load_yaml(base / "env.yaml")
    reward_cfg = load_yaml(base / "reward.yaml")

    merged: Dict[str, Any] = {**sim_cfg, **env_cfg}
    merged["reward"] = reward_cfg
    scene = merged.setdefault("scene", {})
    if not scene.get("type"):
        scene["type"] = infer_scene_type(scene)
    merged["sim_profile"] = profile_lower if profile_lower in profile_files else sim_path.stem
    merged["sim_config_file"] = sim_path.name
    rollout = train_cfg.get("rollout")
    if rollout is not None:
        merged["rollout"] = rollout
    return merged


def load_ppo_and_train(
    config_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    base = config_dir or package_config_dir()
    return load_yaml(base / "ppo.yaml"), load_yaml(base / "train.yaml")
