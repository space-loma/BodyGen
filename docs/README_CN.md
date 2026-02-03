# BodyGen 代码说明文档

## 项目概述

BodyGen 是一个基于强化学习的机器人形态与控制器协同设计（Co-Design）系统。该系统能够自动生成具有不同身体结构的机器人，并同时优化其运动控制器。系统采用三阶段设计流程：骨架变换阶段、属性变换阶段和执行阶段，通过 Transformer 架构处理图结构化的机器人身体信息。

## 代码架构

### 目录结构

项目代码主要包含以下几个核心模块：

```
BodyGen-main/
├── design_opt/                      # 核心设计优化代码
│   ├── agents/                      # 训练智能体
│   │   └── genesis_agent.py         # BodyGenAgent 智能体实现
│   ├── models/                      # 神经网络模型
│   │   ├── bodygen_policy.py        # 策略网络（三阶段动作生成）
│   │   ├── bodygen_critic.py        # 价值函数网络
│   │   └── transformer.py           # Transformer 编码器
│   ├── envs/                        # 仿真环境
│   │   ├── hopper.py                # hopper 环境
│   │   ├── swimmer.py               # swimmer 环境
│   │   ├── ant.py                   # ant 环境
│   │   ├── gap.py                   # gap 地形环境
│   │   └── walker.py                # walker 环境
│   ├── utils/                       # 工具函数
│   │   ├── config.py                # 配置管理
│   │   ├── logger.py                # 日志记录
│   │   └── tools.py                 # 辅助工具
│   ├── cfg/                         # 配置文件
│   │   ├── walker-regular.yml
│   │   ├── walker-medium.yml
│   │   ├── walker-hard.yml
│   │   ├── glider-*.yml
│   │   └── ...
│   ├── conf/                        # Hydra 配置
│   │   └── config.yaml
│   ├── train.py                     # 训练入口
│   └── eval.py                      # 评估入口
├── khrylib/                         # 基础强化学习库
│   ├── rl/
│   │   ├── agents/                  # PPO 智能体基类
│   │   ├── core/                    # 核心组件
│   │   │   ├── policy.py            # 策略基类
│   │   │   ├── critic.py            # 价值函数基类
│   │   │   ├── distributions.py     # 动作分布
│   │   │   └── running_norm.py      # 归一化
│   │   └── envs/                    # MuJoCo 环境基类
│   ├── models/                      # 基础模型
│   │   └── mlp.py                   # 多层感知机
│   └── utils/                       # 工具函数
│       ├── torch.py                 # PyTorch 辅助
│       ├── math.py                  # 数学工具
│       └── mujoco.py                # MuJoCo 辅助
└── assets/                          # 资源文件
    ├── mujoco_envs/                 # MuJoCo 机器人模型 XML
    └── mujoco_terrains/             # 地形文件
```

### 核心类与功能

**BodyGenAgent（genesis_agent.py）**
- 继承自 AgentPPO，是整个训练流程的核心控制器
- 负责环境创建、策略/价值网络初始化、优化器设置
- 实现多线程轨迹采样、PPO 更新、日志记录等功能
- 提供模型保存加载、策略可视化功能

**BodyGenPolicy（bodygen_policy.py）**
- 三阶段策略网络，分别处理骨架变换、属性变换和执行控制
- 每个阶段包含独立的 Transformer 编码器和 MLP 头
- 输出离散动作（骨架变换）或连续动作（属性/控制）

**BodyGenValue（bodygen_critic.py）**
- 价值函数网络，为每个设计阶段估计状态价值
- 包含三个独立的 Transformer 编码器和价值头

**TransformerSimple（transformer.py）**
- 处理变长节点序列的 Transformer 编码器
- 支持掩码注意力机制，处理批处理中的填充节点

**环境类（hopper/swalker/ant/gap/walker.py）**
- 继承自 MuJoCo 环境，实现机器人仿真
- 包含三阶段状态机管理、奖励计算、观察构建等功能

## 三阶段设计流程

BodyGen 采用三个连续的阶段来设计和控制机器人：

### 1. 骨架变换阶段（Skeleton Transform Stage）

该阶段负责机器人的拓扑结构变化，包括添加或移除身体部件。策略网络输出离散动作：0 表示保持不变，1 表示添加子部件，2 表示移除部件（如果允许）。此阶段持续 `skel_transform_nsteps` 步，每步可以修改一个节点。观察空间包含：固定属性（深度、关节范围、是否可添加/移除）、设计参数。

### 2. 属性变换阶段（Attribute Transform Stage）

在确定骨架结构后，该阶段优化身体部件的几何参数。策略网络输出连续动作，包括部件尺寸、关节位置、执行器参数等。动作被缩放后加到当前参数上，或直接作为绝对值（取决于 `abs_design` 设置）。此阶段仅持续 1 步。

### 3. 执行阶段（Execution Stage）

该阶段运行训练好的策略来控制机器人运动。策略输出执行器控制信号，奖励函数主要包含前进速度奖励和控制代价。环境在此阶段与标准强化学习环境类似，直到终止条件满足。

## 配置参数详解

### 全局训练参数（config.yaml）

| 参数名 | 默认值 | 说明 |
|--------|--------|------|
| `num_threads` | 20 | 并行采样线程数，越大采样越快但显存占用越高 |
| `gpu_index` | 0 | 使用的 GPU 编号 |
| `seed` | 1 | 随机种子，确保实验可复现 |
| `max_epoch_num` | 1000 | 训练总轮数 |
| `min_batch_size` | 50000 | 每轮采样的最小轨迹步数 |
| `mini_batch_size` | 2048 | PPO 更新时的小批量大小 |
| `num_optim_epoch` | 10 | 每轮采样的策略更新轮数 |

### PPO 算法参数

| 参数名 | 默认值 | 说明 |
|--------|--------|------|
| `gamma` | 0.995 | 折扣因子，影响未来奖励的权重 |
| `tau` | 0.95 | GAE 参数，影响优势函数估计的偏差-方差权衡 |
| `clip_epsilon` | 0.2 | PPO 截断系数，控制策略更新幅度 |
| `max_grad_norm` | 40 | 梯度裁剪阈值，防止梯度爆炸 |
| `policy_lr` | 5e-5 | 策略网络学习率 |
| `value_lr` | 3e-4 | 价值网络学习率 |
| `lr_decay` | false | 是否启用学习率衰减 |
| `norm_return` | true | 是否对回报进行归一化 |
| `norm_advantage` | true | 是否对优势函数进行归一化 |

### 策略网络配置（policy_specs）

| 参数名 | 默认值 | 说明 |
|--------|--------|------|
| `attr_log_std` | -2.3 | 属性动作的对数标准差初始值 |
| `fix_control_std` | false | 是否固定控制动作的标准差 |
| `fix_attr_std` | false | 是否固定属性动作的标准差 |

**Transformer 配置（skel_transformer_specs 等）：**

| 参数名 | 默认值 | 说明 |
|--------|--------|------|
| `hidden_dim` | 64 | Transformer 隐藏层维度 |
| `block_depth` | 3 | Transformer 块的数量 |
| `norm_type` | pre | 归一化类型，可选 "pre" 或 "post" |
| `pos_emb_type` | index | 位置编码类型，可选 "index" 或 "travel" |

### 价值网络配置（value_specs）

| 参数名 | 默认值 | 说明 |
|--------|--------|------|
| `mlp` | [512, 256] | MLP 隐藏层维度列表 |
| `htype` | tanh | MLP 激活函数类型 |

### 环境配置（env_name.yml）

| 参数名 | 默认值 | 说明 |
|--------|--------|------|
| `env_name` | walker | 环境名称，可选 hopper/swimmer/ant/gap/walker |
| `gamma` | 0.995 | 环境特定的折扣因子 |
| `skel_transform_nsteps` | 5 | 骨架变换阶段的步数 |
| `robot_param_scale` | 1 | 动作参数缩放系数 |
| `max_body_depth` | 4 | 允许的最大身体深度（添加层级数） |
| `enable_remove` | true | 是否允许移除身体部件 |

**奖励配置（reward_specs）：**

| 参数名 | 默认值 | 说明 |
|--------|--------|------|
| `ctrl_cost_coeff` | 1e-4 | 控制代价系数 |
| `alive_bonus` | 0.0 | 存活奖励 |
| `exec_reward_scale` | 1.0 | 执行阶段奖励缩放因子 |

**终止条件（done_condition）：**

| 参数名 | 默认值 | 说明 |
|--------|--------|------|
| `min_height` | 0.7 | 最小高度，低于此值终止 |
| `max_height` | 2.0 | 最大高度，高于此值终止 |
| `max_ang` | 60 | 最大角度（度），超过此值终止 |
| `max_nsteps` | 1000 | 最大步数限制 |

**观察空间配置（obs_specs）：**

| 参数名 | 默认值 | 说明 |
|--------|--------|------|
| `clip_qvel` | true | 是否裁剪速度观测 |
| `use_projected_params` | true | 是否使用投影后的参数 |
| `abs_design` | false | 是否使用绝对参数 |
| `use_body_ind` | true | 是否包含身体索引 |
| `use_body_depth_height` | true | 是否包含深度和高度信息 |
| `use_shortest_distance` | true | 是否包含最短距离信息 |
| `use_position_encoding` | true | 是否包含位置编码 |
| `fc_graph` | false | 是否使用全连接图边 |

**添加身体条件（add_body_condition）：**

| 参数名 | 默认值 | 说明 |
|--------|--------|------|
| `max_nchild` | 1 | 每个节点最大子节点数 |
| `min_nchild` | 0 | 每个节点最小子节点数 |

## 快速上手指南

### 环境安装

```bash
# 创建 conda 环境
conda create -n bodygen python=3.8
conda activate bodygen

# 安装依赖
pip install torch mujoco mujoco-py gymnasium
pip install hydra-core omegaconf wandb tensorboard
pip install numpy pyyaml
```

### 训练新模型

1. 复制配置文件进行修改：

```bash
cp design_opt/cfg/walker-regular.yml design_opt/cfg/my_config.yml
```

2. 修改配置文件中的参数（参考上文参数说明）

3. 运行训练：

```bash
python -m design_opt.train
```

或者通过命令行覆盖配置：

```bash
python -m design_opt.train num_threads=10 max_epoch_num=500 policy_lr=1e-4
```

### 评估与可视化

```bash
# 评估训练好的模型
python -m design_opt.eval --train_dir results/walker-regular/0 --epoch 100

# 可视化策略（带视频录制）
python -m design_opt.eval --train_dir results/walker-regular/0 --save_video

# 暂停设计阶段，仅展示控制效果
python -m design_opt.eval --train_dir results/walker-regular/0 --save_video --pause_design
```

### 使用不同环境

修改配置文件中的 `env_name`：

```yaml
# hopper 环境
env_name: hopper

# swimmer 环境
env_name: swimmer

# ant 环境
env_name: ant

# 穿越 gap 地形
env_name: gap
```

## 常用修改示例

### 1. 调整 Transformer 规模

```yaml
# 更大的模型
policy_specs:
  skel_transformer_specs:
    hidden_dim: 128
    block_depth: 5
  attr_transformer_specs:
    hidden_dim: 128
    block_depth: 5
  control_transformer_specs:
    hidden_dim: 128
    block_depth: 5
```

### 2. 调整学习率

```yaml
policy_lr: 1e-4
value_lr: 5e-4
```

### 3. 调整采样和更新

```yaml
# 增大批量大小（更稳定但更慢）
min_batch_size: 100000
mini_batch_size: 4096

# 减少更新轮数（更快但可能不稳定）
num_optim_epoch: 5
```

### 4. 调整骨架变换行为

```yaml
# 增加骨架变换步数（更多添加/移除机会）
skel_transform_nsteps: 10

# 允许更复杂的结构
add_body_condition:
  max_nchild: 3
max_body_depth: 5
```

### 5. 调整奖励函数

```yaml
reward_specs:
  ctrl_cost_coeff: 1e-3  # 增加控制代价（更平滑的动作）
  alive_bonus: 1.0       # 添加存活奖励
  exec_reward_scale: 0.1 # 缩放整体奖励
```

## 输出文件说明

训练过程中会在 `results/<cfg_id>/` 目录下生成以下文件：

| 文件/目录 | 说明 |
|-----------|------|
| `models/epoch_*.p` | 每隔 `save_model_interval` 保存的检查点 |
| `models/best.p` | 最佳模型检查点 |
| `log/log_train.txt` | 训练日志 |
| `tb/` | TensorBoard 日志（可用 `tensorboard --logdir tb` 查看） |

## 扩展指南

### 添加新环境

1. 在 `design_opt/envs/` 下创建新环境文件，继承 `MujocoEnv`

2. 实现核心方法：
   - `__init__`：初始化环境参数
   - `step`：执行动作，返回 (观察, 奖励, 终止, 截断, 信息)
   - `reset_model`：重置环境状态
   - `get_sim_obs`：构建仿真观测
   - `get_attr_fixed`：构建固定属性观测
   - `get_attr_design`：构建设计参数观测

3. 在 `design_opt/envs/__init__.py` 中注册环境

4. 在 `design_opt/envs/__init__.py` 的 `env_dict` 中添加环境映射

### 添加新的观察特征

在环境类的 `_get_obs` 方法中修改：

```python
def _get_obs(self):
    obs = []
    # 添加新观察
    if 'new_feature' in self.cfg.obs_specs:
        new_obs = self.compute_new_feature()
        all_obs.append(new_obs)
    # ... 其他代码
    return all_obs
```

### 修改网络结构

修改 `transformer.py` 中的 `TransformerBlock` 或 `TransformerSimple` 类，可自定义注意力机制、位置编码、归一化方式等。

## 常见问题

### 1. 显存不足

- 减小 `num_threads`（减少并行采样数）
- 减小 `mini_batch_size`
- 减小 Transformer 的 `hidden_dim`

### 2. 训练不稳定

- 减小学习率 `policy_lr` / `value_lr`
- 增大 `clip_epsilon`
- 启用 `norm_return` 和 `norm_advantage`

### 3. 生成的机器人结构过于简单

- 增加 `skel_transform_nsteps`
- 增大 `max_body_depth`
- 增大 `add_body_condition.max_nchild`

### 4. 评估奖励与训练奖励差异大

- 使用 `--epoch best` 加载最佳检查点
- 检查 `norm_return` 是否启用
- 增加 `eval_batch_size` 以获得更稳定的评估结果
