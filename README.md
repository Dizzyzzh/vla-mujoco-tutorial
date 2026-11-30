# 语言条件 3D 跨障分拣机器人项目（MuJoCo + SmolVLA）

基于 **MuJoCo** 与 **LeRobot v3.0** 搭建的**语言条件跨障桌面分拣仿真与 SmolVLA 微调评测项目**（精简主线版）。

桌面左侧随机放置苹果与橙子（可额外加入红牛罐干扰物），中间设有 **5.5 cm 半透明隔板**防止平推作弊，右侧为蓝/绿双色分拣托盘。项目完整打通了：**多任务环境搭建 → 自动化无碰撞采数（600 条）→ 两阶段 SmolVLA 微调 → 二维闭环评测（`ID` + `Visual OOD`, `N=40`）与 8 类失败归因 → 推理去噪加速消融**。

---

## 核心亮点

1. **真实物理难度的多任务跨障环境（[y_env.py](mujoco_env/y_env.py)、[sorting_objects.xml](asset/sorting_objects.xml)）**
   - 基于 `ROBOTIS OpenManipulator-Y` 6 轴机械臂构建 4 条语言条件分拣任务（苹果/橙子 × 蓝/绿托盘），中间 5.5 cm 隔板强制机械臂学习“抓取 → 抬升越障 → 精准放盘”的 3D 空间弧线。
   - 使用 1:1 平行夹爪联动防挤飞设计、5 条件严格成功判定（盘内位置、无误放、物体静止、夹爪释放、末端抬离安全高度）与高频隔板碰撞检测。
2. **规范的数据采集与防泄露验证（[collectData.py](scripts/collectData.py)、[train_utils.py](scripts/train_utils.py)）**
   - 采集 **600 条**四任务严格均衡（各 150 条）、100% 零隔板碰撞的干净轨迹（共 89,988 帧，平均 150.0 帧/条），其中按 35% 概率注入红牛罐视觉干扰（实得 **202/600 = 33.7%**）。
   - 验证集严格按整条 Episode 切分（留出最后 `596~599` 四条轨迹），杜绝相邻帧数据泄露；同时保留手柄遥操作防脏数据方案（推摇杆开录 / B 键 0.4× 慢速 / Y 键清空重录）。
3. **问题驱动的三轮迭代调优（二维综合成功率 `7.5% → 73.8% → 77.5%`）**
   - 针对早期短视基线与腕部重度增强瓶颈，采用 `chunk=30, n_action_steps=15`、**仅主视角增强 + 腕部洁净**、**Stage-1（30k 步）+ Stage-2 全解冻 VLM 与 SigLIP 视觉编码器（20k 步，轻量主视角扰动无遮挡）**，在 `N=40` 严苛闭环评测中将 `ID` 成功率从 `5.0%` 提升至 **`75.0%`**、`Visual OOD`（红牛罐干扰）从 `10.0%` 提升至 **`80.0%`**（提升 **8 倍**）。
4. **Flow Matching 推理加速消融（提速 2.39 倍，172.9 FPS）**
   - 通过重规划周期消融（`n_action_steps=15`）与去噪步数消融（`10 → 3` 步），单步平均推理延迟从 `13.79 ms` 降至 **`5.78 ms`（172.9 FPS）**，`ID` 成功率由 `72.5%` 升至 **`75.0%`**（隔板碰撞率降至 **`5.0%`**），`Visual OOD` 升至 **`80.0%`**，综合成功率达到 **`77.5% (62/80)`**。

---

## 闭环演示效果（Agent View + Wrist View）

> 以下 GIF 均在相同随机种子 `seed=100` 下由 `SmolVLA v3` 无界面闭环运行导出：

| `ID` 标准场景 (`172 steps`) | `Visual OOD` 红牛罐干扰 (`167 steps`) |
| :---: | :---: |
| ![ID Rollout](media/demo_smolvla_v3_id_pass.gif) | ![Visual OOD Rollout](media/demo_smolvla_v3_visual_ood_pass.gif) |

---

## 实验迭代与消融结果

### 1. SmolVLA 三轮调优与推理加速演进（`N=40` 回合，固定种子 `100~139`）

| 迭代版本 | 核心改动 | `ID` 成功率 | `Visual OOD` (红牛罐) | 综合成功率 | 隔板碰撞率 | Avg ms (FPS) | 关键现象与问题定位 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **SmolVLA v1** *(基线, `N=20`)* | `chunk=5`，仅训动作专家 | 5.0% (1/20) | 10.0% (2/20) | 7.5% (3/40) | 47.5% | 44.15 ms (22.7) | 离线误差很低但闭环短视（0.25s），频繁犹豫超时与撞隔板 |
| **SmolVLA v2_600** | 600 条干净数据 + `chunk=30, n=15` + 主视角增强（30k 步） | **75.0% (30/40)** | 72.5% (29/40) | 73.75% (59/80) | **7.5%** | 13.85 ms (72.2) | 长时域动作块与充分轮次让越障与抗干扰成型；仍留有 12 次近距 `grasp_fail` |
| **SmolVLA v3_600** | 全解冻 VLM + SigLIP 联合精调（20k 步，轻量主视角扰动无遮挡） | 72.5% (29/40) | **75.0% (30/40)** | 73.75% (59/80) | 8.75% | 13.79 ms (72.5) | 近距 `grasp_fail` 减半（`12 → 6`），`Visual OOD` 抓取率升至 **90.0%** |
| **SmolVLA v3_600 (3步去噪)** | Flow Matching 去噪步数 `10 -> 3` | **75.0% (30/40)** | **80.0% (32/40)** | **77.5% (62/80)** | **7.5%** *(ID 5.0%)* | **5.78 ms (172.9)** | 推理提速 **2.39×**，`reach_timeout` 归零（`0/80`），`Visual OOD` 突破 **80%** |

### 2. 失败归因演化（`ID + Visual OOD` 闭环统计）

| 模型版本 | 评测回合数 | 失败总数 | `wrong_object` | `distractor_hijack` | `wrong_tray` | `release_or_retreat_fail` | `barrier_drop` | `transit_drop` | `grasp_fail` | `reach_timeout` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SmolVLA v1` *(基线)* | 40 | 37 | 10 | 1 | 0 | 0 | 9 | 2 | 4 | 11 |
| `SmolVLA v2_600` | 80 | 21 | **3** | **0** | **0** | 0 | **2** | 3 | 12 | 1 |
| `SmolVLA v3_600` (10步) | 80 | 21 | **3** | **0** | 1 | 0 | 4 | 6 | **6** | 1 |
| `SmolVLA v3_600` (3步去噪) | 80 | **18** | 4 | 1 | **0** | 0 | 4 | **2** | 7 | **0** |

### 3. 消融实验

- **重规划周期消融（`SmolVLA v3_600`, `ID` 40 回合，10 步去噪）**：`n_action_steps=15`（每 0.75s 重规划）成功率 **72.5% (29/40)**、平均延迟 `13.95 ms (71.7 FPS)`、`transit_drop=3`；缩至 `n=8` 后成功率降至 **67.5% (27/40)**、延迟增至 `24.54 ms (40.8 FPS)` 且 `transit_drop` 翻倍至 **6**，说明 Flow Matching 每次重推理重新采样噪声，过频重规划易引发越障途中轨迹切换抖动。
- **去噪步数消融（`SmolVLA v3_600`, `ID + Visual OOD` 各 40 回合）**：去噪步数 `10 步 -> 3 步` 后，推理延迟从 `13.79 ms (72.5 FPS)` 降至 **`5.78 ms (172.9 FPS)`**（提速 **2.39×**），`ID` 成功率从 `72.5%` 升至 **`75.0%`**（碰撞率 `7.5% -> 5.0%`），`Visual OOD` 从 `75.0%` 升至 **`80.0%`**，整体成功率提升至 **`77.5% (62/80)`**。

### 4. 训练收敛与验证集开环评估曲线

| `SmolVLA v2_600` 训练收敛 (`30k steps, loss -> 0.0446`) | `SmolVLA v3_600` 联合精调收敛 (`20k steps, loss -> 0.0223`) | `SmolVLA v3_600` 验证集开环 MAE (`ep596: 0.0193, avg: 0.0207`) |
| :---: | :---: | :---: |
| ![SmolVLA v2 Loss](media/smolvla_v2_loss.png) | ![SmolVLA v3 Loss](media/smolvla_v3_loss.png) | ![SmolVLA v3 Eval MAE](media/smolvla_v3_eval_mae.png) |

---

## 核心代码导读（极简精读版）

项目由 **6 个简洁脚本** 驱动，底层 `mujoco_env/` 与 `asset/` 为开源仿真底座：

| 文件 | 职责 | 你需要关注的核心内容 |
| :--- | :--- | :--- |
| [scripts/collectData.py](scripts/collectData.py) | 手柄/键盘遥操作采数 | 数据集字段定义、推摇杆开录 / B 键 0.4× 慢速 / Y 键清空重录 |
| [scripts/visualizeData.py](scripts/visualizeData.py) | 数据集 GUI 回放 | 恢复物体初位与指令并重演动作，用于抽检演示质量 |
| [scripts/train_utils.py](scripts/train_utils.py) | 训练通用工具 | `split_train_val_episodes` 防泄露切分、`VisualAugmentor`（兼容 4D/5D 张量）、MAE 评估 |
| [scripts/train_smolvla.py](scripts/train_smolvla.py) | **SmolVLA 微调主线** | 标准训练模板：加载权重 → 冻层开关 → 梯度累积与 `bf16` 混合精度循环 → 留出集评估 |
| [scripts/eval_benchmark.py](scripts/eval_benchmark.py) | 闭环评测与失败归因 | `SUITES` 定义、动作队列缓存推理、`classify_failure` 8 类归因、`--num-denoising-steps` 消融 |
| [scripts/deploy.py](scripts/deploy.py) | 交互式开窗演示 | 加载微调后权重并传入自定义英文指令跑闭环演示 |
| `mujoco_env/y_env.py` | 仿真环境（底座） | `TASKS` 4 条指令、手柄映射、5 条件 `check_success()` 与碰撞检测 |

---

## 快速运行命令

```bash
# 1. 安装依赖与烟雾测试
pip install -r requirements.txt
pip install --no-deps -e .
python -m unittest discover -s tests -v

# 2. 手柄遥操作采数与 GUI 回放检查（注：600 条自动化无碰撞数据可通过 main 分支 auto_collect.py 生成）
python -m scripts.collectData --num-episodes 20 --task-mode cycle
python -m scripts.visualizeData --dataset-root ./dataset/smolvla_dataset_600 --episode 0 --once

# 3. 两阶段 SmolVLA 微调（600 条干净数据）
# Stage-1: 冻结视觉与 VLM 主干，仅微调动作专家（主视角开启增强，腕部保持洁净）
python -m scripts.train_smolvla \
  --pretrained-path lerobot/smolvla_base --dataset-root ./dataset/smolvla_dataset_600 \
  --output-dir ./ckpt/smolvla_v2_600 --chunk-size 30 --n-action-steps 15 \
  --steps 30000 --batch-size 32 --warmup-steps 1000 --image-aug

# Stage-2: 全解冻 VLM + SigLIP 视觉编码器联合精调（轻量主视角扰动、关闭随机遮挡）
python -m scripts.train_smolvla \
  --pretrained-path ./ckpt/smolvla_v2_600 --dataset-root ./dataset/smolvla_dataset_600 \
  --output-dir ./ckpt/smolvla_v3_600 --chunk-size 30 --n-action-steps 15 \
  --steps 20000 --batch-size 16 --grad-accum-steps 2 --lr 1.5e-5 --warmup-steps 500 \
  --no-train-expert-only --no-freeze-vision-encoder \
  --aug-color-jitter 0.05 --aug-noise-std 0.005 --aug-erasing-prob 0.0 --save-every 5000

# 4. 二维闭环基准评测（N=40, 3 步去噪加速）与交互式部署
python -m scripts.eval_benchmark \
  --ckpt-path ./ckpt/smolvla_v3_600 --suites id,visual_ood --episodes-per-suite 40 \
  --num-denoising-steps 3 --output-dir ./eval_results/smolvla_v3_600_d3
python -m scripts.deploy --ckpt-path ./ckpt/smolvla_v3_600 --ood-distractor --instruction "Pick up the apple and place it in the blue tray."
```

---

## Acknowledgements

- 仿真结构改编自 [lerobot-mujoco-tutorial](https://github.com/jeongeun980906/lerobot-mujoco-tutorial)
- 策略与数据集框架基于 HuggingFace [LeRobot](https://github.com/huggingface/lerobot)
- 机械臂模型来自 [robotis_mujoco_menagerie](https://github.com/ROBOTIS-GIT/robotis_mujoco_menagerie)，物体网格来自 [YCB Object Set](https://www.ycbbenchmarks.com/)
