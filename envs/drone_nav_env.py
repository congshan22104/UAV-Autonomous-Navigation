"""Gym environment for depth-based drone navigation."""

import logging
import numpy as np
import gym
import pybullet as p

from drone_nav_rl.sim.simulator import Simulator
from drone_nav_rl.utils.config import infer_scene_type
from drone_nav_rl.envs import observation as obs_mod
from drone_nav_rl.envs import action as action_mod
from drone_nav_rl.envs.reward import RewardManager


class DroneNavEnv(gym.Env):
    def __init__(self, env_params):
        super().__init__()
        self.env_params = env_params
        self._init_simulation()
        self.observation_space = obs_mod.build_observation_space(env_params)
        self.action_manager = action_mod.ActionManager(env_params)
        self.action_space = self.action_manager.action_space
        self.action_idx_to_delta = self.action_manager.action_idx_to_delta
        self.reward_manager = RewardManager(env_params)
        self._max_episode_steps = self.env_params["episode"]["max_episode_timesteps"]
        self._action_repeat = self.env_params["episode"]["action_repeat"]

        self.episode_total_reward = 0
        self.episode_component_rewards = {name: 0.0 for name in self.reward_manager.names}

    def _sample_altitude(self):
        region = self.sim.scene_region
        z_min, z_max = region["z_min"], region["z_max"]
        if region.get("z_sampling", "uniform") == "low":
            return z_min + np.random.beta(2.0, 6.0) * (z_max - z_min)
        return np.random.uniform(z_min, z_max)

    def _sample_target_altitude(self):
        region = self.sim.scene_region
        z = self._sample_altitude()
        target_z_min = region.get("target_z_min")
        if target_z_min is not None:
            z = max(float(target_z_min), z)
        return z

    def _init_simulation(self):
        scene_region = self.env_params["scene"]["region"]
        obstacle_params = self.env_params["scene"]["obstacle"]
        drone_params = self.env_params["drone"]
        scene_block = self.env_params["scene"]
        scene_type = scene_block.get("type") or infer_scene_type(scene_block)
        use_ground = self.env_params["scene"].get("use_ground", True)
        city_cfg = self.env_params["scene"].get("city", {})
        voxel_size = self.env_params["scene"].get("voxel", {}).get("size", None)
        map_cfg = self.env_params["scene"].get("map", {})
        building_path = map_cfg.get("building_path", None)
        map_scale = map_cfg.get("scale", 1.0)
        map_position = map_cfg.get("position", [0, 0, 0])
        map_orientation = map_cfg.get("orientation", [0, 0, 0, 1])

        self.sim = Simulator(
            use_gui=self.env_params["use_gui"],
            scene_type=scene_type,
            scene_region=scene_region,
            obstacle_params=obstacle_params,
            drone_params=drone_params,
            voxel_size=voxel_size,
            building_path=building_path,
            map_scale=map_scale,
            map_position=map_position,
            map_orientation=map_orientation,
            use_ground=use_ground,
            city_cfg=city_cfg,
        )

    def reset(self):
        logging.info("仿真环境重置 ...")
        self.sim.reset()
        self.step_count = 0
        self.sim.drone.target_position = self.generate_target_positions()
        self._draw_start_and_target_markers()
        self.sim.drone.set_orientation()
        obs, sensor_grid = self._observation_and_sensor_grid()
        self.episode_total_reward = 0
        self.episode_component_rewards = {name: 0.0 for name in self.reward_manager.names}
        return obs

    def _observation_and_sensor_grid(self):
        """返回 (pooled 观测向量, 用于 reward / 日志的归一化二维传感器栅格)。"""
        grid = self.sim.drone.get_depth_image()
        obs = obs_mod.get_observation_vector_from_depth(grid, self.env_params)
        return obs, grid

    def step(self, action):
        self.step_count += 1

        velocity = self.action_manager.compute_velocity(action, self.sim)
        is_collided, nearest_info = self.sim.step(velocity, self._action_repeat)
        is_arrived = self.check_arrived()
        is_timeout = self.step_count >= self._max_episode_steps

        done = is_collided or is_arrived or is_timeout

        self.sim.drone.set_orientation()

        obs, sensor_grid = self._observation_and_sensor_grid()

        total_reward, component_rewards = self.reward_manager.compute(
            self, obs, is_arrived, is_collided, depth_image=sensor_grid
        )

        dr = self.sim.drone
        min_depth_real_from_depth = obs_mod.min_distance_m_from_normalized_grid(dr, sensor_grid)
        near, far = obs_mod.sensor_normalized_near_far(dr)
        min_depth_real_from_obs = float(np.min(obs)) * (far - near) + near

        info = dict(
            step_count=self.step_count,
            done=done,
            collision=is_collided,
            arrival=is_arrived,
            timeout=is_timeout,
            min_depth_real_from_depth=min_depth_real_from_depth,
            min_depth_real_from_obs=min_depth_real_from_obs,
            min_depth_gap=abs(min_depth_real_from_depth - min_depth_real_from_obs),
        )

        for name, reward in component_rewards.items():
            self.episode_component_rewards[name] += reward
        self.episode_total_reward += sum(component_rewards.values())

        if done:
            info["episode/total_reward"] = self.episode_total_reward
            for name, total in self.episode_component_rewards.items():
                info[f"episode/{name}"] = total

        return obs, total_reward, done, info

    def generate_target_positions(self):
        side_mode = self.sim.scene_region.get("spawn_mode", "uniform")
        side_band_ratio = float(self.sim.scene_region.get("side_band_ratio", 0.15))
        start_pos = self.sim.drone.state.position
        preset_modes = frozenset({"square_outside", "diameter_outside"})
        if side_mode in preset_modes:
            goal_xy = getattr(self.sim, "_preset_goal_xy", None)
            if goal_xy is None:
                logging.info("spawn_mode=%s 未设置 _preset_goal_xy，回退为均匀采样", side_mode)
            else:
                gx, gy = goal_xy
                z = self._sample_target_altitude()
                target_position = [gx, gy, z]
                logging.info("🚁 目标在外扩正方形对边: %s", target_position)
                return target_position

        x_min, x_max = self.sim.scene_region["x_min"], self.sim.scene_region["x_max"]
        if side_mode == "cross_map":
            width = x_max - x_min
            band = max(width * side_band_ratio, 1.0)
            if start_pos[0] <= x_min + band:
                x = np.random.uniform(x_max - band, x_max)
            else:
                x = np.random.uniform(x_min, x_min + band)
        else:
            x = np.random.uniform(x_min, x_max)
        y = np.random.uniform(self.sim.scene_region["y_min"], self.sim.scene_region["y_max"])
        z = self._sample_target_altitude()
        target_position = [x, y, z]
        logging.info("🚁 目标位置: %s", target_position)
        return target_position

    def get_obs(self):
        return obs_mod.get_observation_vector(self.sim, self.env_params)

    def check_arrived(self, arrival_threshold=5.0):
        distance_to_target = np.linalg.norm(
            np.array(self.sim.drone.state.position) - np.array(self.sim.drone.target_position)
        )
        return distance_to_target <= arrival_threshold

    def _draw_start_and_target_markers(self):
        if not self.env_params.get("use_gui", False):
            return
        start = self.sim.drone.state.position
        target = np.array(self.sim.drone.target_position)

        # Start marker (green)
        p.addUserDebugLine((start + np.array([0, 0, -1.5])).tolist(), (start + np.array([0, 0, 1.5])).tolist(), [0, 1, 0], 4.0, 0)
        p.addUserDebugText("START", start.tolist(), [0, 1, 0], textSize=1.8, lifeTime=0)

        # Target marker (red)
        p.addUserDebugLine((target + np.array([0, 0, -1.5])).tolist(), (target + np.array([0, 0, 1.5])).tolist(), [1, 0, 0], 4.0, 0)
        p.addUserDebugText("GOAL", target.tolist(), [1, 0, 0], textSize=1.8, lifeTime=0)

    def close(self):
        pass

