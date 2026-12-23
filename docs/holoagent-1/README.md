# HoloAgent-1

**Horizon Robotics HoloAgent Team**

[Project Page](https://horizonrobotics.github.io/robot_lab/holoagent_1/) · [Technical Report (arXiv PDF)](https://arxiv.org/pdf/2612.35204)

HoloAgent-1 is a unified Robot-Use Agent (RUA) framework for navigation and manipulation by individual robots and heterogeneous robot teams, in simulation and in the real world. The Harness uses observations, tool feedback, and task memory to decide whether to continue, recover, or replan.

## System Overview

<a href="https://raw.githubusercontent.com/HorizonRobotics/robot_lab/master/holoagent_1/assets/holoagent-1-framework-v4-report.svg"><img src="https://raw.githubusercontent.com/HorizonRobotics/robot_lab/master/holoagent_1/assets/holoagent-1-framework-v4-report.svg" alt="HoloAgent-1 architecture: RUA Harness, shared tool layer, and environment adaptation" width="900"/></a>

## Demos

Short clips from simulation and real-world deployments.

| R2R-CE Route Following | HM3D-OVON Object Search |
|:---:|:---:|
| <img src="assets/demos/r2r-route-following.gif" alt="R2R-CE route-following simulation" width="420"/> | <img src="assets/demos/ovon-object-search.gif" alt="HM3D-OVON object-search simulation" width="420"/> |

| RoboDojo: Agent-Guided Object Sorting | Multi-Robot Laundry (Real World) |
|:---:|:---:|
| <img src="assets/demos/robodojo-agent-orchestration.gif" alt="RoboDojo object sorting with HWM-0 tool calls and agent subtask replanning" width="420"/> | <img src="assets/demos/multi-robot-laundry.gif" alt="Selected clips from a real-world laundry workflow with three robot types" width="420"/> |

| LiDAR Mapping and Localization | Vision-only tool stack |
|:---:|:---:|
| <img src="assets/demos/lidar-mapping-localization.gif" alt="LiDAR-based mapping and localization on a real robot" width="420"/> | <img src="assets/demos/vision-only-navigation.gif" alt="Stereo localization, depth estimation, and traversable-area estimation" width="420"/> |

## Core Contributions

- **A unified RUA framework for navigation and manipulation.** One Harness plans subtasks, invokes navigation or manipulation policies, and checks progress. Its offline recursive self-improvement (RSI) process uses execution records to refine the Harness and evaluates each revision before adoption.
- **Scaling from individual robots to heterogeneous teams.** A main agent assigns ready subtasks based on robot capabilities and task dependencies. Robot subagents manage local execution and report progress, enabling the main agent to coordinate parallel work and cross-robot handoffs.
- **A shared tool layer for simulation and real-world deployment.** Standardized tool calls, feedback, and environment adapters let the same Harness access navigation, manipulation, and other robot capabilities across environments.

## Capabilities

| Area | Integrated capabilities |
| --- | --- |
| Simulation evaluation | R2R-CE instruction following and HM3D-OVON open-vocabulary object navigation, plus RoboDojo manipulation. |
| Expanded shared tool stack | HoloNav-0 for route following and object search, HoloBrain-0.5 for general-purpose manipulation, HoloMotion-2 for humanoid whole-body control, and HWM-0 for world-model-based manipulation. The Harness invokes these models through a shared tool interface. |
| Active exploration | [HoloNav-0](#holonav-0) supports active-exploration navigation without requiring a prebuilt map, in simulation and on real robots. |
| Vision-only tool stack | Mapping, localization, perception, obstacle avoidance, and navigation. |

## Results

| Evaluation | Result |
| --- | --- |
| R2R-CE Rand100 development set | HoloAgent-1 + HoloNav-0 achieves **93.00%** route-following success, versus **94.00%** for the human reference. |
| HM3D-OVON-120 | HoloAgent-1 + HoloNav-0 achieves **70.83%** object-search success at the **0.25 m** threshold. |
| RoboDojo 210-episode manipulation subset | Adding HoloAgent-1 raises success from **25.50% to 39.50%** with mid-trained HWM-0 and from **43.50% to 53.33%** with post-trained HWM-0, compared with standalone HWM-0 at the same checkpoints. |

In a real-world laundry application, HoloAgent-1 coordinates two humanoid robots, one wheeled dual-arm robot, and two fixed dual-arm stations across **15 interdependent subtasks**. The main agent uses execution feedback to schedule tasks in parallel and coordinate handoffs between robots.

## HoloNav-0

[![📄 arXiv](https://img.shields.io/badge/📄-arXiv-b31b1b)](https://arxiv.org/abs/2611.36834)

**HoloNav-0 supports active-exploration navigation in both simulation and real-world deployments.** HoloAgent-1 can invoke HoloNav-0 alongside perception, memory, and motion tools to explore unfamiliar environments. HoloNav-0 also supplies navigation policies for the R2R-CE and HM3D-OVON evaluations above.

## Code Availability

The HoloAgent-1 code release is planned for **early January 2027** in this repository. Until then, the setup and deployment instructions in the root README apply to HoloAgent-0.

## 📚 Publications & Citation

If you find our project useful, please consider citing it:

```bibtex
@misc{zhou2026holoagent1,
      title={{HoloAgent-1} Technical Report},
      author={Xiaolin Zhou and Tingyang Xiao and Pengna Li and Jialiang Han and Boyang Yu and Zhijie Ni and Liu Liu and Yucheng Wang and Zhizhong Su},
      year={2026},
      eprint={2612.35204},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.35204},
}
```

```bibtex
@misc{li2026holonav0,
      title={{HoloNav-0}: Specialist Foundation Models as Tools for Generalist Navigation},
      author={Pengna Li and Kangyi Wu and Yucheng Wang and Xiaolin Zhou and Kailin Lyu and Xihan Ma and Yance Fang and Zhizhong Su and Nanning Zheng},
      year={2026},
      eprint={2611.36834},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2611.36834},
}
```
