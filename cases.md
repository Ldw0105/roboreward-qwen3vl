# 测试案例

| 样本 | 人工核验参考分 | 末帧原模型 → LoRA | 多帧原模型 → LoRA |
| --- | ---: | ---: | ---: |
| `test-01449` 把白布盖到椅子上 | 2 | 3 → 2 | 3 → 2 |
| `test-02326` 把紫色方块完全推入左柜，直到看不见 | 3 | 4 → 3 | 5 → 5 |

## 途中失败，白布留在桌上

`test-01449` 中，夹爪接触白布后抬起，回合结束时白布仍留在桌上。末帧和多帧的预测均从原模型的 3 分调至参考分 2，各减少 1 分绝对误差。 [源视频](https://huggingface.co/datasets/teetone/RoboReward/resolve/469b9af76e8539e8d2ac553b081307738fd92ca5/test/robo_arena/eeaaf64b-fdf7-43b2-8b29-f4618902800c_F_left.mp4)

## 部分完成，紫色方块仍然可见

`test-02326` 中，夹爪把紫色方块送至柜口，带黄色标记的一面在结束时仍可见。末帧预测从 4 改为参考分 3。多帧在微调前后都给出 5 分，对完成度高估 2 分。 [源视频](https://huggingface.co/datasets/teetone/RoboReward/resolve/469b9af76e8539e8d2ac553b081307738fd92ca5/test/taco_play/taco_play_originalsplit_train_index_2379.mp4)

两个案例的帧序号、采集时间、源视频名和模型原始输出收录于配对明细。 [逐题记录](results/test-comparison/paired.jsonl)
