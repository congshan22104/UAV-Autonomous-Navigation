# Drone navigation RL

基于 **PyBullet** 的无人机导航仿真，算法为 **PPO + GRU/LSTM Actor-Critic**（离散动作）。

## 环境依赖

- Python 3.10+（推荐 Conda 环境，例如已装好 `pybullet`、`torch`、`gym`）
- **训练实验跟踪**：使用 [SwanLab](https://swanlab.cn)（需 `pip install swanlab` 并登录/配置密钥；未安装时训练会降级为仅本地日志，不中断）
- **GPU + 远程 GUI**（可选）：在集群上用 `vglrun` 跑带界面的 PyBullet

## 项目结构

| 路径 | 说明 |
|------|------|
| `configs/` | 拆分 YAML：`env.yaml`、`reward.yaml`、`ppo.yaml`、`train.yaml`，以及多份仿真档案（见下） |
| `envs/` | `DroneNavEnv`、动作/观测、奖励 |
| `sim/` | 仿真器、无人机、城市场景/真实 STL 场景等 |
| `algos/` | PPO、RNN 网络、`RolloutBuffer`、归一化与 reward scaling |
| `runners/` | `train`、`eval`、`play`、`run_checkpoint` |
| `utils/` | 配置合并、`merge_env_config`、日志与随机种子 |
| `assets/` | URDF、STL 等模型资源 |

## 仿真配置（多档案，`sim_profile`）

在 **`configs/train.yaml`** 中设置：

```yaml
sim_profile: city          # 随机城市（静态建筑）
# sim_profile: real        # 真实 STL 建筑
# sim_profile: city_dynamic # 城市 + 动态障碍物
```

合并规则（`utils/config.py` → `merge_env_config`）：

| `sim_profile` | 读入的仿真文件 |
|---------------|----------------|
| `city` | `configs/sim_city.yaml` |
| `real` | `configs/sim_real.yaml` |
| `city_dynamic` | `configs/sim_city_dynamic.yaml` |

若 `sim_profile` 指向的文件不存在，会直接报错（不再回退到其它默认文件）。合并后的字典里会附带 `sim_profile`、`sim_config_file` 便于复现实验。

### 城市 / 动态城市场景要点（节选）

- **地面**：城市模式下可为与城市半径一致的地台（见 `sim/simulator.py`）。
- **起终点**：`sim_city*.yaml` 中可配置 `spawn_mode`（如 `diameter_outside`）、`start_z_fixed`、`target_z_min` 等。
- **课程训练**：`train.yaml` 中 `curriculum_buildings: [50, 80, 100]` 会在训练过程中逐步提高 `scene.city.num_buildings`（仅推断为静态 `city` 时生效，见 `utils.config.infer_scene_type`）。
- **动态障碍**：`sim_city_dynamic.yaml` 内 `scene.city.dynamic_obstacles` 控制数量、振幅、速度、尺寸与高度。

### 真实地图

- `sim_real.yaml`：有 `scene.map.building_path` 时推断为真实网格场景；`scene.map` 指向 STL/OBJ 等，可配 `scale` / `position` / `orientation`。

## 动作与速度

- `configs/env.yaml`：`action.type`（如 `discrete_adjust`）与 **`action.speed`**（标量，当前默认 **5.0**）会传入 `envs/action.py` 控制指令速度模长。

## 训练

在**仓库根目录** `/home/congshan/uav`（或等价根路径）执行，以便资源相对路径解析正确：

```bash
python -m runners.train
python -m drone_nav_rl.runners.train --config-dir /path/to/custom/configs --device cuda:0
```

### SwanLab

- `train.yaml`：`swanlab_project`、`swanlab_mode`（如 `online`）
- 安装：`pip install swanlab`，按官方文档完成登录

### 远程带界面训练（示例）

```bash
vglrun python -m drone_nav_rl.runners.train --device cuda:0
```

（需本机/集群已正确配置 VirtualGL 与显示。）

## 评测与回放

训练运行会在 `log_root/<run_name>/` 下写入 `config/`、`models/` 等。

```bash
python -m drone_nav_rl.runners.eval /path/to/run_dir --episodes 50 --device cuda:0
python -m drone_nav_rl.runners.play /path/to/run_dir --device cpu
```

`play` 默认为单局 GUI；多局可优先用 `eval` 或自行循环调用环境。

## 从单独权重加载（`checkpoints/final_model.zip`）

权重格式为 `torch.save({"ac": ...})`（扩展名 `.zip` 为 PyTorch 序列化容器）。可用：

```bash
python -m drone_nav_rl.runners.run_checkpoint \
  --checkpoint drone_nav_rl/checkpoints/final_model.zip \
  --episodes 20 \
  --device cuda:0
```

```bash
vglrun python -m drone_nav_rl.runners.run_checkpoint \
  --checkpoint drone_nav_rl/checkpoints/final_model.zip \
  --play \
  --device cuda:0
```

`--config-dir` 可指向与训练一致的配置目录；无 GUI 评测时 runner 会强制 `use_gui: false` 以避免无显示器崩溃。

## 默认资源路径说明

- 无人机 URDF：`configs` 中 `drone.urdf_path`（如 `drone_nav_rl/assets/urdf/cf2x.urdf`）
- 若 URDF 引用 `cf2.dae`，需与 URDF 同目录

## Legacy

历史导入（`env.navigation_env.NavigationEnv`、`model.ppo_discrete_rnn`、`sim.world.World`、`train_ppo_discrete_rnn.py`）若仍存在，会转发到本包；新代码请直接使用 `drone_nav_rl` 包路径。
