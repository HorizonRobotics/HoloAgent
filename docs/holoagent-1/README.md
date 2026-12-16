# HoloAgent-1

**Horizon Robotics HoloAgent Team**

[Project Page](https://horizonrobotics.github.io/robot_lab/holoagent_1/) · [Technical Report (PDF)](HoloAgent-1-Technical-Report.pdf)

HoloAgent-1 is a unified Robot-Use Agent (RUA) framework for navigation and manipulation by individual robots and heterogeneous robot teams, in simulation and in the real world. The Harness uses observations, tool feedback, and task memory to decide whether to continue, recover, or replan.

## Core Contributions

- **A unified RUA framework for navigation and manipulation.** One Harness plans subtasks, invokes navigation or manipulation policies, and checks progress. Its offline recursive self-improvement (RSI) process uses execution records to refine the Harness and evaluates each revision before adoption.
- **Scaling from individual robots to heterogeneous teams.** A main agent assigns ready subtasks based on robot capabilities and task dependencies. Robot subagents manage local execution and report progress, enabling the main agent to coordinate parallel work and cross-robot handoffs.
- **A shared tool layer for simulation and real-world deployment.** Standardized tool calls, feedback, and environment adapters let the same Harness access navigation, manipulation, and other robot capabilities across environments.

## Results

| Evaluation | Result |
| --- | --- |
| R2R-CE Rand100 development set | **93.00%** navigation success with HoloNav-0, versus **94.00%** for the human reference. |
| HM3D-OVON-120 | **70.83%** object-search success at the **0.25 m** threshold with HoloNav-0. |
| RoboDojo 210-episode manipulation subset | Hybrid Execution raises success from **25.50% to 39.50%** with mid-trained HWM-0 and from **43.50% to 53.33%** with post-trained HWM-0, relative to standalone execution at each checkpoint. |

In a real-world laundry application, HoloAgent-1 coordinates two humanoid robots, one wheeled dual-arm robot, and two fixed dual-arm stations across **15 interdependent subtasks**. The main agent uses execution feedback to schedule tasks in parallel and coordinate handoffs between robots.

## HoloNav-0

[![📄 arXiv](https://img.shields.io/badge/📄-arXiv-b31b1b)](https://arxiv.org/abs/2611.36834)

> ***HoloNav-0*** is the navigation policy used by HoloAgent-1 for route following and object search in the simulation benchmarks above.

## Code Availability

HoloAgent-1 code is coming soon and will be released in this repository. The setup and deployment instructions in the root README currently cover HoloAgent-0.

## Citation

```bibtex
@techreport{zhou2026holoagent1,
  title       = {HoloAgent-1 Technical Report},
  author      = {Zhou, Xiaolin and Xiao, Tingyang and Li, Pengna and Han, Jialiang and Yu, Boyang and Ni, Zhijie and Liu, Liu and Wang, Yucheng and Su, Zhizhong},
  institution = {Horizon Robotics HoloAgent Team},
  year        = {2026}
}
```

```bibtex
@misc{li2026holonav0,
  title         = {{HoloNav-0}: Specialist Foundation Models as Tools for Generalist Navigation},
  author        = {Pengna Li and Kangyi Wu and Yucheng Wang and Xiaolin Zhou and Kailin Lyu and Xihan Ma and Yance Fang and Zhizhong Su and Nanning Zheng},
  year          = {2026},
  eprint        = {2611.36834},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2611.36834}
}
```
