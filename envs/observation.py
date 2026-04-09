"""Depth grid observation helpers."""

import ast
import numpy as np
from gym import spaces


def build_observation_space(env_params):
    if "dim" in env_params.get("observation", {}):
        dim = env_params["observation"]["dim"]
        return spaces.Box(low=0, high=1, shape=(dim,), dtype=np.float32)
    return spaces.Box(low=0, high=1, shape=(16,), dtype=np.float32)


def grid_shape_from_config(env_params):
    if "grid_shape" in env_params.get("observation", {}):
        return ast.literal_eval(env_params["observation"]["grid_shape"])
    return (4, 4)


def pool_depth_image(depth_image, grid_shape=(4, 4)):
    assert isinstance(depth_image, np.ndarray), "Input must be a NumPy array"
    assert depth_image.ndim == 2, f"Expected 2D array, got {depth_image.shape}"

    H, W = depth_image.shape
    rows, cols = grid_shape
    h_step, w_step = H // rows, W // cols

    pooled = np.empty((rows, cols), dtype=depth_image.dtype)

    for i in range(rows):
        for j in range(cols):
            region = depth_image[i * h_step : (i + 1) * h_step, j * w_step : (j + 1) * w_step]
            pooled[i, j] = np.min(region)

    return pooled


def sensor_normalized_near_far(drone):
    """深度相机归一化距离图使用的 (near, far)，与 Drone.get_depth_image 一致。"""
    near = float(getattr(drone, "depth_near", 0.5))
    far = float(getattr(drone, "depth_far", 100.0))
    return near, far


def min_distance_m_from_normalized_grid(drone, normalized_grid) -> float:
    near, far = sensor_normalized_near_far(drone)
    min_norm = float(np.min(np.asarray(normalized_grid, dtype=np.float64)))
    return min_norm * (far - near) + near


def get_observation_vector(sim, env_params):
    depth_image = sim.drone.get_depth_image()
    return get_observation_vector_from_depth(depth_image, env_params)


def get_observation_vector_from_depth(depth_image, env_params):
    grid_shape = grid_shape_from_config(env_params)
    obs = pool_depth_image(depth_image, grid_shape)
    return obs.flatten()


