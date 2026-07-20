---
name: arm-skill
description: |
  Skill for triggering predefined robot arm actions through the official OpenClaw control interfaces.

  **Use this skill when:**
  - The user explicitly requests an arm action
  - The task requires a predefined arm skill such as wave, grasp, or reset
  - The user asks how to trigger arm actions through HTTP or ROS topics
  - The task involves manipulation but only through documented arm skill interfaces
---

# Arm Skill

Use this skill for predefined arm actions.

## Preferred Interfaces

1. HTTP:
   - `POST /api/arm/{skill}`

2. ROS topic:
   - `arm_signal_pub`

## Supported Arm Skills

The following predefined arm skills are supported:

| id  | skill name                    | 中文含义 |
|-----|-------------------------------|-----------|
| 99  | `release_arm`                 | 松开手臂 / 释放机械臂 |
| 1   | `turn_back_wave`              | 转身挥手 |
| 11  | `blow_kiss_with_both_hands`   | 双手飞吻 |
| 12  | `blow_kiss_with_left_hand`    | 左手飞吻 |
| 13  | `blow_kiss_with_right_hand`   | 右手飞吻 |
| 15  | `both_hands_up`               | 双手举起 |
| 17  | `clamp`                       | 夹取 / 抓夹 |
| 18  | `high_five`                   | 击掌 |
| 19  | `hug`                         | 拥抱 |
| 20  | `make_heart_with_both_hands`  | 双手比心 ❤️ |
| 21  | `make_heart_with_right_hand`  | 右手比心 |
| 22  | `refuse`                      | 拒绝（摆手 / 否定动作） |
| 23  | `right_hand_up`               | 右手举起 |
| 24  | `ultraman_ray`                | 奥特曼发射光线（经典姿势） |
| 25  | `wave_under_head`             | 头下挥手 |
| 26  | `wave_above_head`             | 头上挥手 / 打招呼 / 高挥手 |
| 27  | `shake_hand`                  | 握手 |
| 28  | `box_left_hand_win`           | 左手出拳胜利 |
| 29  | `box_right_hand_win`          | 右手出拳胜利 |
| 30  | `box_both_hand_win`           | 双拳胜利姿态 |
| 33  | `right_hand_on_heart`         | 右手放胸前（表示真诚 / 感谢） |
| 34  | `both_hands_up_deviate_right` | 双手举起并向右偏 |
| 36  | `forward_push`                | 向前推 |

## Workflow

1. Confirm the requested arm action name and target robot are explicit.
2. Check that the robot service or ROS interface for arm control is available.
3. Prefer one of the supported predefined arm skills listed above.
4. Trigger the action through the documented HTTP or ROS interface.
5. Observe the response and report success, failure, or the need for clarification.

## Safety Rules

- Confirm the requested arm action is explicit and safe before execution.
- Prefer predefined skill names instead of free-form motion generation.
- Do not expose FIFO internals to the user.
- Do not trigger arm motion when the workspace, nearby people, or collision risk is unclear.
- Remember that `release_arm` executes automatically after a gesture for safety.
- Do not attempt multiple gestures simultaneously.
- Consecutive gestures must be separated by at least 5 seconds.
- Respect FSM constraints for arm actions and check robot state when needed. Arm actions are only allowed in FSM IDs `{500, 501, 801}` when required by the runtime.

## Example

See `assets/arm_examples.sh`.
