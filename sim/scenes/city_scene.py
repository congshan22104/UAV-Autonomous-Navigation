import logging
import random
from math import pi, sin

import pybullet as p


class CityScene:
    """Dense city generator inside an axis-aligned square footprint (XY) and max height (Z)."""

    def __init__(
        self,
        city_half_extent_xy=250.0,
        volume_height_m=120.0,
        num_buildings=450,
        min_size=8.0,
        max_size=28.0,
        low_height=(10.0, 35.0),
        high_height=(40.0, 120.0),
        high_ratio=0.3,
        min_gap=2.0,
        max_trials=20000,
        dynamic_cfg=None,
    ):
        self.city_half_extent_xy = float(city_half_extent_xy)
        self.volume_height_m = float(volume_height_m)
        self.num_buildings = num_buildings
        self.min_size = min_size
        self.max_size = max_size
        self.low_height = low_height
        self.high_height = high_height
        self.high_ratio = high_ratio
        self.min_gap = min_gap
        self.max_trials = max_trials
        self.placed = []
        self.dynamic_cfg = dynamic_cfg or {}
        self.dynamic_obstacles = []

    def build(self):
        self.placed.clear()
        self.dynamic_obstacles.clear()
        placed_count = 0

        for _ in range(self.max_trials):
            if placed_count >= self.num_buildings:
                break
            x, y = self._sample_point_in_square()
            sx = random.uniform(self.min_size, self.max_size)
            sy = random.uniform(self.min_size, self.max_size)
            if not self._aabb_inside_square(x, y, sx, sy):
                continue
            if self._overlaps(x, y, sx, sy):
                continue

            if random.random() < self.high_ratio:
                h = random.uniform(*self._clamped_height_range(self.high_height))
            else:
                h = random.uniform(*self._clamped_height_range(self.low_height))

            col = p.createCollisionShape(
                p.GEOM_BOX,
                halfExtents=[sx / 2.0, sy / 2.0, h / 2.0],
            )
            color = [0.4 + random.random() * 0.4, 0.4 + random.random() * 0.4, 0.45 + random.random() * 0.35, 1.0]
            vis = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[sx / 2.0, sy / 2.0, h / 2.0],
                rgbaColor=color,
            )
            p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=[x, y, h / 2.0],
            )
            self.placed.append((x, y, sx, sy))
            placed_count += 1

        logging.info("🏙️ 城市场景生成完成: %d/%d 栋", placed_count, self.num_buildings)
        self._build_dynamic_obstacles()

    def _clamped_height_range(self, height_pair):
        lo, hi = float(height_pair[0]), float(height_pair[1])
        cap = self.volume_height_m
        lo = max(0.0, min(lo, cap))
        hi = max(lo, min(hi, cap))
        return lo, hi

    def _sample_point_in_square(self):
        h = self.city_half_extent_xy
        return random.uniform(-h, h), random.uniform(-h, h)

    def _aabb_inside_square(self, x, y, sx, sy):
        h = self.city_half_extent_xy
        return abs(x) + sx * 0.5 <= h and abs(y) + sy * 0.5 <= h

    def _motion_inside_square(self, x, y, sx, sy, move_range, axis):
        """沿 axis 在 ±move_range 内摆动时，AABB 不越过城区正方形边界。"""
        h = self.city_half_extent_xy
        ax, ay = float(axis[0]), float(axis[1])
        if abs(ax) >= abs(ay):
            return abs(x) + sx * 0.5 + move_range <= h and abs(y) + sy * 0.5 <= h
        return abs(y) + sy * 0.5 + move_range <= h and abs(x) + sx * 0.5 <= h

    def _overlaps(self, x, y, sx, sy):
        for ox, oy, osx, osy in self.placed:
            if abs(x - ox) < (sx + osx) * 0.5 + self.min_gap and abs(y - oy) < (sy + osy) * 0.5 + self.min_gap:
                return True
        return False

    def _build_dynamic_obstacles(self):
        if not self.dynamic_cfg.get("enabled", False):
            return
        num_dynamic = int(self.dynamic_cfg.get("num_obstacles", 20))
        move_range = float(self.dynamic_cfg.get("move_range", 12.0))
        speed_min = float(self.dynamic_cfg.get("speed_min", 0.8))
        speed_max = float(self.dynamic_cfg.get("speed_max", 2.2))
        size_min = float(self.dynamic_cfg.get("size_min", 3.0))
        size_max = float(self.dynamic_cfg.get("size_max", 7.0))
        height_min = float(self.dynamic_cfg.get("height_min", 8.0))
        height_max = float(self.dynamic_cfg.get("height_max", 16.0))

        attempts = 0
        while len(self.dynamic_obstacles) < num_dynamic and attempts < num_dynamic * 60:
            attempts += 1
            x, y = self._sample_point_in_square()
            sx = random.uniform(size_min, size_max)
            sy = random.uniform(size_min, size_max)
            hm = min(float(height_max), self.volume_height_m)
            h = random.uniform(float(height_min), max(float(height_min), hm))
            if not self._aabb_inside_square(x, y, sx, sy):
                continue
            axis = random.choice([(1.0, 0.0), (0.0, 1.0)])
            if not self._motion_inside_square(x, y, sx, sy, move_range, axis):
                continue
            if self._overlaps(x, y, sx, sy):
                continue

            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[sx / 2.0, sy / 2.0, h / 2.0])
            vis = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[sx / 2.0, sy / 2.0, h / 2.0],
                rgbaColor=[0.95, 0.65, 0.15, 1.0],
            )
            body_id = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=[x, y, h / 2.0],
            )
            self.dynamic_obstacles.append(
                {
                    "id": body_id,
                    "origin": (x, y, h / 2.0),
                    "axis": axis,
                    "range": move_range,
                    "omega": random.uniform(speed_min, speed_max) / max(1.0, move_range),
                    "phase": random.uniform(0.0, 2.0 * pi),
                }
            )

        logging.info("🚧 动态障碍物生成完成: %d/%d", len(self.dynamic_obstacles), num_dynamic)

    def update_dynamic_obstacles(self, sim_time_s: float):
        if not self.dynamic_obstacles:
            return
        for obs in self.dynamic_obstacles:
            ox, oy, oz = obs["origin"]
            ax, ay = obs["axis"]
            disp = obs["range"] * sin(obs["omega"] * sim_time_s + obs["phase"])
            x = ox + ax * disp
            y = oy + ay * disp
            p.resetBasePositionAndOrientation(obs["id"], [x, y, oz], [0, 0, 0, 1])

