"""Action-space definition and velocity mapping (class-based)."""

import numpy as np
from gym import spaces


class ActionComponent:
    def __init__(self, name: str, env_params: dict):
        self.name = name
        self.env_params = env_params
        self.action_speed = float(env_params["action"].get("speed", 15.0))

    def build_space(self):
        raise NotImplementedError

    def compute_velocity(self, action, sim):
        raise NotImplementedError

    @staticmethod
    def _target_direction_angles(sim):
        current_position = np.array(sim.drone.state.position)
        target_position = np.array(sim.drone.target_position)
        direction_vector = target_position - current_position
        norm = np.linalg.norm(direction_vector)
        if norm < 1e-3:
            return np.pi / 2, 0.0, direction_vector
        theta = np.arccos(direction_vector[2] / norm)
        phi = np.arctan2(direction_vector[1], direction_vector[0])
        return theta, phi, direction_vector


class CartesianAction(ActionComponent):
    def build_space(self):
        return (
            spaces.Box(
                low=np.array([-15.0, -15.0, -15.0], dtype=np.float32),
                high=np.array([15.0, 15.0, 15.0], dtype=np.float32),
                dtype=np.float32,
            ),
            None,
        )

    def compute_velocity(self, action, sim):
        return np.array(action, dtype=np.float32)


class SphericalAction(ActionComponent):
    def build_space(self):
        return (
            spaces.Box(
                low=np.array([0.0, 0.0, -np.pi], dtype=np.float32),
                high=np.array([15.0, np.pi, np.pi], dtype=np.float32),
                dtype=np.float32,
            ),
            None,
        )

    def compute_velocity(self, action, sim):
        v, theta, phi = action
        vx = v * np.sin(theta) * np.cos(phi)
        vy = v * np.sin(theta) * np.sin(phi)
        vz = v * np.cos(theta)
        return np.array([vx, vy, vz], dtype=np.float32)


class AdjustAction(ActionComponent):
    def build_space(self):
        angle_range = eval(self.env_params["action"]["range"])
        return (
            spaces.Box(
                low=np.array([-angle_range * np.pi, -angle_range * np.pi], dtype=np.float32),
                high=np.array([angle_range * np.pi, angle_range * np.pi], dtype=np.float32),
            ),
            None,
        )

    def compute_velocity(self, action, sim):
        delta_theta = action[0]
        delta_phi = action[1]
        v_horiz = self.action_speed
        v_vert = min(5.0, self.action_speed)
        theta, phi, _ = self._target_direction_angles(sim)
        theta_new = np.clip(theta + delta_theta, 0, np.pi)
        phi_new = phi + delta_phi
        vx_unit = np.sin(theta_new) * np.cos(phi_new)
        vy_unit = np.sin(theta_new) * np.sin(phi_new)
        vz_unit = np.cos(theta_new)
        horiz_norm = np.linalg.norm([vx_unit, vy_unit])
        if horiz_norm < 1e-6:
            vx = 0.0
            vy = 0.0
        else:
            vx = v_horiz * (vx_unit / horiz_norm)
            vy = v_horiz * (vy_unit / horiz_norm)
        vz = v_vert * np.sign(vz_unit)
        return np.array([vx, vy, vz], dtype=np.float32)


class DiscreteAdjustAction(ActionComponent):
    def build_space(self):
        angle_range = eval(self.env_params["action"]["range"])
        angle_options = [-angle_range * np.pi, 0.0, angle_range * np.pi]
        idx_to_delta = [(dx, dy) for dx in angle_options for dy in angle_options]
        return spaces.Discrete(9), idx_to_delta

    def compute_velocity(self, action, sim):
        _, idx_to_delta = self.build_space()
        delta_theta, delta_phi = idx_to_delta[action]
        theta, phi, _ = self._target_direction_angles(sim)
        theta_new = np.clip(theta + delta_theta, 0, np.pi)
        phi_new = phi + delta_phi
        vx_unit = np.sin(theta_new) * np.cos(phi_new)
        vy_unit = np.sin(theta_new) * np.sin(phi_new)
        vz_unit = np.cos(theta_new)
        speed = self.action_speed
        return np.array([speed * vx_unit, speed * vy_unit, speed * vz_unit], dtype=np.float32)


class DiscreteAdjust2Action(ActionComponent):
    def __init__(self, name: str, env_params: dict, horizon_only_theta: bool = False):
        super().__init__(name, env_params)
        self.horizon_only_theta = horizon_only_theta

    def build_space(self):
        angle_range = eval(self.env_params["action"]["range"])
        if self.horizon_only_theta:
            theta_options = [0.0]
            phi_options = [angle_range * (i / 7.0 - 0.5) * np.pi for i in range(8)]
            idx_to_delta = [(d_theta, d_phi) for d_theta in theta_options for d_phi in phi_options]
            return spaces.Discrete(len(idx_to_delta)), idx_to_delta
        angle_options = [-angle_range * np.pi, 0.0, angle_range * np.pi]
        idx_to_delta = [(dx, dy) for dx in angle_options for dy in angle_options]
        return spaces.Discrete(9), idx_to_delta

    def compute_velocity(self, action, sim):
        _, idx_to_delta = self.build_space()
        v_horiz = self.action_speed
        v_vert_max = min(5.0, self.action_speed)
        horizontal_threshold = 2.0
        delta_theta, delta_phi = idx_to_delta[action]
        theta, phi, direction_vector = self._target_direction_angles(sim)
        theta_new = np.clip(theta + delta_theta, 0, np.pi)
        phi_new = phi + delta_phi
        vx_unit = np.sin(theta_new) * np.cos(phi_new)
        vy_unit = np.sin(theta_new) * np.sin(phi_new)
        vz_unit = np.cos(theta_new)
        horizontal_dist = np.linalg.norm(direction_vector[:2])

        if horizontal_dist < horizontal_threshold:
            vz_target = v_vert_max * np.sign(direction_vector[2])
            dir_unit = np.array([vx_unit, vy_unit, vz_unit], dtype=np.float32)
            if abs(dir_unit[2]) > 1e-6:
                scale = abs(vz_target / dir_unit[2])
                v_raw = dir_unit * scale
                v_raw[2] = vz_target
            else:
                v_raw = np.array([0.0, 0.0, vz_target], dtype=np.float32)
            return v_raw.astype(np.float32)

        horiz_norm = np.linalg.norm([vx_unit, vy_unit])
        if horiz_norm < 1e-6:
            vx = 0.0
            vy = 0.0
        else:
            vx = v_horiz * (vx_unit / horiz_norm)
            vy = v_horiz * (vy_unit / horiz_norm)
        vz = vz_unit * v_horiz
        if abs(vz) > v_vert_max:
            vz = v_vert_max * np.sign(vz)
        return np.array([vx, vy, vz], dtype=np.float32)


class HorizonDiscreteAdjustNAction(ActionComponent):
    def __init__(self, name: str, env_params: dict, angle_options):
        super().__init__(name, env_params)
        self.angle_options = angle_options

    def build_space(self):
        return spaces.Discrete(len(self.angle_options)), self.angle_options

    def compute_velocity(self, action, sim):
        _, angle_options = self.build_space()
        delta_phi = angle_options[action]
        theta, phi, _ = self._target_direction_angles(sim)
        theta_new = theta
        phi_new = phi + delta_phi
        vx_unit = np.sin(theta_new) * np.cos(phi_new)
        vy_unit = np.sin(theta_new) * np.sin(phi_new)
        vz_unit = np.cos(theta_new)
        speed = self.action_speed
        return np.array([speed * vx_unit, speed * vy_unit, speed * vz_unit], dtype=np.float32)


def build_action_component(env_params):
    mode = env_params["action"]["type"]
    if mode == "cartesian":
        return CartesianAction("cartesian", env_params)
    if mode == "spherical":
        return SphericalAction("spherical", env_params)
    if mode == "adjust":
        return AdjustAction("adjust", env_params)
    if mode == "discrete_adjust":
        return DiscreteAdjustAction("discrete_adjust", env_params)
    if mode == "discrete_adjust_2":
        return DiscreteAdjust2Action("discrete_adjust_2", env_params, horizon_only_theta=False)
    if mode == "horizon_discrete_adjust_2":
        return DiscreteAdjust2Action("horizon_discrete_adjust_2", env_params, horizon_only_theta=True)
    if mode == "horizon_discrete_adjust_3":
        return HorizonDiscreteAdjustNAction("horizon_discrete_adjust_3", env_params, [-1 / 8 * np.pi, 0.0, 1 / 8 * np.pi])
    if mode == "horizon_discrete_adjust_5":
        return HorizonDiscreteAdjustNAction(
            "horizon_discrete_adjust_5",
            env_params,
            [-1 / 4 * np.pi, -1 / 8 * np.pi, 0.0, 1 / 8 * np.pi, 1 / 4 * np.pi],
        )
    if mode == "horizon_discrete_adjust_7":
        return HorizonDiscreteAdjustNAction(
            "horizon_discrete_adjust_7",
            env_params,
            [-3 / 8 * np.pi, -1 / 4 * np.pi, -1 / 8 * np.pi, 0.0, 1 / 8 * np.pi, 1 / 4 * np.pi, 3 / 8 * np.pi],
        )
    raise ValueError(f"Unsupported control mode: '{mode}'")


class ActionManager:
    """Single action policy for the env: one `ActionComponent` + stable discrete mapping."""

    def __init__(self, env_params: dict):
        self.env_params = env_params
        self._component = build_action_component(env_params)
        self.action_space, self.action_idx_to_delta = self._component.build_space()

    def compute_velocity(self, action, sim):
        return self._component.compute_velocity(action, sim)


def build_action_space(env_params):
    """Compatibility wrapper."""
    mgr = ActionManager(env_params)
    return mgr.action_space, mgr.action_idx_to_delta


def compute_velocity_from_action(env_params, action, action_idx_to_delta, sim):
    """Compatibility wrapper (creates a fresh manager; prefer env-held ActionManager)."""
    return ActionManager(env_params).compute_velocity(action, sim)
