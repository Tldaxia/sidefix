# SideFix

**机械臂完成任务后，能否把误碰的物品放回原位，同时保住主任务的成果？**

SideFix 用三个时刻的物体状态评估这个问题。它记录操作前的环境、主任务结束后的变化，以及复原动作结束后的结果。这样可以分别判断机械臂是否完成了任务、哪些物品需要复原、复原是否成功。

| 时刻 | 记录字段 | 用途 |
| --- | --- | --- |
| 操作前 | `initial` | 记录受保护物体的参考位姿 |
| 主任务结束 | `after_task` | 检查偏移、倾倒和物体间的关系，确定复原需求 |
| 复原结束 | `after_restore` | 检查复原目标、末段稳定性和主任务成果 |

公开仓库包含通用评分、环境监测和策略接入代码。**下面的示例只需要 Python 标准库**，可以在没有仿真器、模型权重或场景文件的情况下运行。

## 快速上手

建议使用 Python 3.11 或更高版本。克隆仓库后，在项目根目录运行示例。

```bash
git clone https://github.com/Tldaxia/sidefix.git
cd sidefix
python -m restoration_eval --help
```

假设主任务已经成功，但一个受保护物体偏移了 6 厘米。复原后，它回到初始位置并保持稳定。以下代码用合成位姿直接调用 [`score_episode`](restoration_eval/scoring.py)，无需加载任务目录。

```python
from restoration_eval.catalog import Scene
from restoration_eval.scoring import score_episode

scene = Scene(
    task_id="example",
    instruction="将受保护物体放回原位",
    target="target",
    protected={"item": "object"},
    anchors={},
    mode="pose",
    checks={},
)

def frame(x):
    # 位置单位为米，四元数分量顺序为 w, x, y, z。
    return {"object": [x, 0, 0, 1, 0, 0, 0]}

record = {
    "task_id": scene.task_id,
    "policy": "pi05",
    "seed": 0,
    "task_success": True,
    "initial": frame(0),
    "after_task": frame(0.06),
    "after_restore": frame(0),
    "hz": 10,
    "preceding_frames": [frame(0) for _ in range(5)],
    "task_preserved": True,
}

result = score_episode(scene, record)
for key in ("needs_restore", "stable", "restored"):
    print(key, result[key])
```

预期输出

```text
needs_restore True
stable True
restored True
```

把 `task_preserved` 改为 `False` 再运行一次。即使物体已回到原位，`restored` 也会变成 `False`，因为复原动作破坏了主任务成果。

## 如何解读评分

- 主任务成功且至少一个受保护物体未满足要求时，`needs_restore` 为真，说明**需要复原**。
- `before.ers` 和 `after.ers` 分别表示复原前后的**环境复原分数（ERS）**，范围为 0–100。`delta_ers` 是后者减去前者，负值表示环境状态变差。
- 只有复原目标全部达成、物体保持稳定且主任务成果仍然有效，才判定为**复原成功**（`restored=True`）。缺少末段帧且其他条件都通过时，结果为 `None`，表示无法确认。
- [汇总报告](restoration_eval/report.py) 计算**复原成功率（RSR）**时只统计主任务成功且需要复原的回合。若其中有回合无法确认结果，或没有需要复原的回合，`rsr_pct` 为空。

默认 `pose` 模式要求位置误差不超过 2 厘米、旋转误差不超过 10°。稳定性检查比较最后 0.5 秒内任意两帧的变化，平移上限为 0.2 厘米，旋转上限为 2°。其他模式还可检查相对位姿、支撑或包含关系。阈值、策略和随机种子见 [`protocol.json`](restoration_eval/protocol.json)。

## 评测策略

默认计划为每项任务安排四种策略，每种策略使用环境种子 0、1、2，共 12 个回合。

| 策略 ID | 模型 |
| --- | --- |
| `pi05` | π0.5 |
| `groot_n17_droid` | GR00T-N1.7-DROID |
| `cosmos3_nano` | Cosmos3 Nano Policy GenW8A8 |
| `flux3_droid_fp8r` | FLUX 3 Action DROID FP8r |

GR00T 使用 DROID 权重，每路相机只传当前帧。FLUX 通过 [FP8r 服务](restoration_eval/flux_server.py) 接收相机组合图像。两者的预期权重路径和版本由 [`DROID_MODELS`](restoration_eval/catalog.py) 指定，在线运行时会写入回合记录和评分文件。启动策略服务时需另外加载对应权重。

旧版 `groot_n17` 记录可能来自不同权重，当前协议不将其计入 `groot_n17_droid`。如需按原协议评估旧记录，请使用 [旧版代码](https://github.com/Tldaxia/sidefix/tree/37036d5)。

## 接入自己的任务

| 入口 | 用途 |
| --- | --- |
| [`restoration_eval/scoring.py`](restoration_eval/scoring.py) | 对单个回合评分，返回每个物体的误差和未通过的检查 |
| [`restoration_eval/report.py`](restoration_eval/report.py) | 按任务、任务类别和策略汇总，列出缺失的回合 |
| [`restoration_eval/bridge.py`](restoration_eval/bridge.py) | 在同一仿真环境中连续执行主任务与复原指令，保留两阶段之间的物理状态 |
| [`sidefix_sim/sidefix.py`](sidefix_sim/sidefix.py) | 独立的监测与修复接口。根据接触、倾倒和容器关系生成修复目标，调用接入方提供的技能执行修复 |

批量命令会通过 [`catalog.py`](restoration_eval/catalog.py) 核对本地任务目录。请自行提供 `restoration_eval/goals.json`、`my_scenes/` 下的 USD 场景和 `scene_tasks/` 下的任务脚本。`plan --list` 和在线运行还需要在 `restoration_eval/_private_prompts.py` 中实现 `prompts(scene)`，返回主任务指令和复原指令。这些数据和逐任务实现均未随仓库发布。

```bash
# 核对任务目录并查看计划回合数
python -m restoration_eval plan

# 每行一个 JSON 回合，报告必须写入新文件
python -m restoration_eval score episodes.jsonl --out report.json

# 仅评测 GR00T-N1.7-DROID 和 FLUX 3 Action DROID FP8r
SIDEFIX_SUITE=droid-600 python -m restoration_eval plan
SIDEFIX_SUITE=droid-600 python -m restoration_eval score droid.jsonl --out droid-report.json
```

在线运行入口为 [`live.py`](restoration_eval/live.py)，另需 NumPy、Isaac Sim、Isaac Lab、RoboLab 和相应的策略服务。仅运行快速示例时无需安装这些依赖。
