import pybullet as p
import pybullet_data
import logging
import numpy as np 

from drone_nav_rl.sim.drones import Drone
from drone_nav_rl.sim.scenes import RandomScene, VoxelizedRandomScene, RealScene, CityScene

class Simulator:
    def __init__(
        self,
        use_gui,
        scene_type,
        scene_region,
        obstacle_params,
        drone_params,
        voxel_size=None,
        building_path="assets/building/building.obj",
        map_scale=1.0,
        map_position=None,
        map_orientation=None,
        use_ground=True,
        city_cfg=None,
    ):
        self.use_gui = use_gui

        # 场景尺寸
        self.scene_size_x = scene_region["x_max"] - scene_region["x_min"]
        self.scene_size_y = scene_region["y_max"] - scene_region["y_min"]
        self.scene_size_z = scene_region["z_max"] - scene_region["z_min"]

        # 参数缓存
        self.scene_type = scene_type
        self.scene_region = scene_region
        self.obstacle_params = obstacle_params
        self.drone_params = drone_params
        self.voxel_size = voxel_size
        self.building_path = building_path
        self.map_scale = map_scale
        self.map_position = map_position if map_position is not None else [0, 0, 0]
        self.map_orientation = map_orientation if map_orientation is not None else [0, 0, 0, 1]
        self.use_ground = use_ground
        self.city_cfg = city_cfg if city_cfg is not None else {}
        self.sim_time_s = 0.0
        self._preset_goal_xy = None

        # 初始化内容
        self.scene = None
        self.drone = None

        self.reset()

    def _connect_pybullet(self):
        if p.getConnectionInfo()['isConnected']:
            logging.info("已连接到 PyBullet，正在断开以避免重复连接。")
            p.disconnect()
        if self.use_gui:
            p.connect(p.GUI)
            self._setup_camera()
        else:
            p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8)

    def _setup_camera(self):
        camera_target = [0, 0, 0]
        camera_yaw = 45
        camera_pitch = -45
        p.resetDebugVisualizerCamera(
            cameraDistance=600,
            cameraYaw=camera_yaw,
            cameraPitch=camera_pitch,
            cameraTargetPosition=camera_target
        )

    def _load_ground(self):
        if not self.use_ground:
            return

        # 城市场景：正方形薄地面；若起点在外扩环上，默认地面能盖住 inner + 2*ring_outside
        if self.scene_type in ["city", "city_dynamic"]:
            x_span = float(self.scene_region["x_max"] - self.scene_region["x_min"])
            y_span = float(self.scene_region["y_max"] - self.scene_region["y_min"])
            base_side = max(x_span, y_span)
            spawn_mode = self.scene_region.get("spawn_mode", "uniform")
            outside = float(
                self.scene_region.get("ring_outside_m", self.scene_region.get("diameter_outside_m", 0.0))
            )
            if spawn_mode in ("square_outside", "diameter_outside") and outside > 0:
                base_side = base_side + 2.0 * outside
            side = float(self.scene_region.get("ground_side_m", base_side))
            half = 0.5 * side
            thickness = 0.2
            hz = 0.5 * thickness
            half_extents = [half, half, hz]
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
            vis = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=half_extents,
                rgbaColor=[0.14, 0.16, 0.19, 1.0],
            )
            p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=[0.0, 0.0, -hz],
            )
            return

        p.loadURDF("plane.urdf")

    def _city_inner_half_extent_xy(self) -> float:
        """城区正方形半边长（建筑落在 [-H,H]^2）。"""
        if self.city_cfg.get("city_side_m") is not None:
            return float(self.city_cfg["city_side_m"]) / 2.0
        return float(self.city_cfg.get("city_radius", 250.0))

    @staticmethod
    def _ring_outside_m(region: dict) -> float:
        return float(region.get("ring_outside_m", region.get("diameter_outside_m", 10.0)))

    @staticmethod
    def _sample_xy_on_square_edge(half: float, edge_idx: int) -> tuple:
        u = float(np.random.uniform(-half, half))
        if edge_idx == 0:
            return u, -half
        if edge_idx == 1:
            return half, u
        if edge_idx == 2:
            return u, half
        return -half, u

    @staticmethod
    def _perimeter_xy_from_ray(x: float, y: float, half: float) -> tuple:
        if abs(x) < 1e-9 and abs(y) < 1e-9:
            return float(half), 0.0
        t = half / max(abs(x), abs(y))
        return float(x * t), float(y * t)

    def _build_scene(self):
        logging.info("🔧 Building scene ...")

        if self.scene_type == "random":
            self.scene = RandomScene(
                scene_size_x=self.scene_size_x,
                scene_size_y=self.scene_size_y,
                scene_size_z=self.scene_size_z,
                num_obstacles=self.obstacle_params["num_obstacles"],
                min_radius=self.obstacle_params["min_radius"],
                max_radius=self.obstacle_params["max_radius"],
                min_height=self.obstacle_params["min_height"],
                max_height=self.obstacle_params["max_height"]
            )
        elif self.scene_type == "real":
            self.scene = RealScene(
                mesh_path=self.building_path,
                scale=self.map_scale,
                position=self.map_position,
                orientation=self.map_orientation,
            )
        elif self.scene_type == "voxelized":
            self.scene = VoxelizedRandomScene(
                scene_size_x=self.scene_size_x,
                scene_size_y=self.scene_size_y,
                scene_size_z=self.scene_size_z,
                num_obstacles=self.obstacle_params["num_obstacles"],
                min_radius=self.obstacle_params["min_radius"],
                max_radius=self.obstacle_params["max_radius"],
                min_height=self.obstacle_params["min_height"],
                max_height=self.obstacle_params["max_height"],
                voxel_size=self.voxel_size
            )
        elif self.scene_type in ["city", "city_dynamic"]:
            dynamic_cfg = self.city_cfg.get("dynamic_obstacles", {})
            if self.scene_type != "city_dynamic":
                dynamic_cfg = {**dynamic_cfg, "enabled": False}
            city_half = self._city_inner_half_extent_xy()
            vol_h = float(self.city_cfg.get("city_volume_height_m", 120.0))
            self.scene = CityScene(
                city_half_extent_xy=city_half,
                volume_height_m=vol_h,
                num_buildings=int(self.city_cfg.get("num_buildings", 420)),
                min_size=float(self.city_cfg.get("min_size", 8.0)),
                max_size=float(self.city_cfg.get("max_size", 30.0)),
                low_height=tuple(self.city_cfg.get("low_height", [8.0, 35.0])),
                high_height=tuple(self.city_cfg.get("high_height", [45.0, 120.0])),
                high_ratio=float(self.city_cfg.get("high_ratio", 0.35)),
                min_gap=float(self.city_cfg.get("min_gap", 1.5)),
                dynamic_cfg=dynamic_cfg,
            )
        else:
            raise ValueError(f"Unsupported scene_type: {self.scene_type}")

        self.scene.build()

    def _spawn_drone(self):
        """
        spawn_mode（scene.region）：
        - square_outside / diameter_outside（后者为兼容别名）：在内城正方形半边长 city_side_m/2
          外再外扩 ring_outside_m（或 diameter_outside_m）所形成的正方形**周界**上随机取起点，
          在**对边**周界上再随机取终点 xy（见 env.generate_target_positions 用 _preset_goal_xy）。
        - 其它：在 region 的 x/y/z 盒内均匀随机，不筛碰撞。
        """
        spawn_mode = self.scene_region.get("spawn_mode", "uniform")
        self._preset_goal_xy = None
        preset_modes = ("square_outside", "diameter_outside")

        init_pos_config = self.drone_params["init_pos"]
        if init_pos_config == "random":
            if spawn_mode in preset_modes:
                inner = self._city_inner_half_extent_xy()
                outside = self._ring_outside_m(self.scene_region)
                half_out = inner + outside
                edge = int(np.random.randint(0, 4))
                x, y = self._sample_xy_on_square_edge(half_out, edge)
                opp = (edge + 2) % 4
                gx, gy = self._sample_xy_on_square_edge(half_out, opp)
                z = float(np.random.uniform(self.scene_region["z_min"], self.scene_region["z_max"]))
                init_pos = [float(x), float(y), z]
                self._preset_goal_xy = (float(gx), float(gy))
                logging.info(
                    "🚁 spawn_mode=%s: inner_half=%.1f + %.1f m → ring=%.1f start=%s goal_xy=%s",
                    spawn_mode,
                    inner,
                    outside,
                    half_out,
                    init_pos,
                    self._preset_goal_xy,
                )
            else:
                x = float(np.random.uniform(self.scene_region["x_min"], self.scene_region["x_max"]))
                y = float(np.random.uniform(self.scene_region["y_min"], self.scene_region["y_max"]))
                z = float(np.random.uniform(self.scene_region["z_min"], self.scene_region["z_max"]))
                init_pos = [x, y, z]
                logging.info("🚁 spawn_mode=%s (random in region): %s", spawn_mode, init_pos)
        else:
            init_pos = list(init_pos_config)
            if spawn_mode in preset_modes:
                inner = self._city_inner_half_extent_xy()
                outside = self._ring_outside_m(self.scene_region)
                half_out = inner + outside
                x, y = float(init_pos[0]), float(init_pos[1])
                sx, sy = self._perimeter_xy_from_ray(x, y, half_out)
                gx, gy = self._perimeter_xy_from_ray(-x, -y, half_out)
                init_pos[0], init_pos[1] = sx, sy
                self._preset_goal_xy = (gx, gy)
            logging.info("🚁 固定起点 spawn_mode=%s: %s", spawn_mode, init_pos)

        urdf_path = self.drone_params["urdf_path"]
        drone_scale = float(self.drone_params.get("scale", 1.0))
        self.drone = Drone(
            index=0,
            team="blue",
            init_pos=init_pos,
            urdf_path=urdf_path,
            color=[0, 0, 1, 1],
            model_scale=drone_scale,
            depth_camera=self.drone_params.get("depth_camera"),
        )
        return init_pos

    def reset(self):
        logging.info("重置仿真环境...")
        self.sim_time_s = 0.0
        self._preset_goal_xy = None
        self._connect_pybullet()
        self._load_ground()
        self._build_scene()
        self._spawn_drone()
        logging.info("仿真环境重置完成。")

    def step(self, velocity, num_steps=30):
        is_collided = False
        collision_check_interval = 30
        for i in range(num_steps):
            if hasattr(self.scene, "update_dynamic_obstacles"):
                self.scene.update_dynamic_obstacles(self.sim_time_s)
            p.resetBaseVelocity(self.drone.id, linearVelocity=velocity)
            p.stepSimulation()
            self.sim_time_s += 1.0 / 240.0
            # time.sleep(1. / 240.)
            if i % collision_check_interval == 0:
                is_collided, nearest_info = self.drone.check_collision()
                if is_collided:
                    break
        if self.use_gui:
            self.drone.draw_trajectory()
        self.drone.update_state()
        
        return is_collided, nearest_info