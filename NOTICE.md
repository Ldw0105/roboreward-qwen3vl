# 上游来源

- 基础模型为 Qwen 团队的 Qwen3-VL-2B-Instruct，模型提交为 `89644892e4d85e24eaac8bacfd4f463576704203`，模型页标明 Apache-2.0。随仓库归档的 LoRA 文件是本次训练保存的适配器。发布时将其配置中的基础模型路径改为上游模型 ID 并记录固定提交，权重文件的 SHA-256 保持与实测测试协议一致。 [固定模型版本](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203) · [Qwen 官方仓库](https://github.com/QwenLM/Qwen3-VL) · [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)
- 源视频、任务文本与参考分来自 Tony Lee 等人的 RoboReward，数据提交为 `469b9af76e8539e8d2ac553b081307738fd92ca5`，数据卡标明 CC BY 4.0。项目以分层抽取的小样本生成索引、采样帧和本地预测记录。 [固定数据版本](https://huggingface.co/datasets/teetone/RoboReward/tree/469b9af76e8539e8d2ac553b081307738fd92ca5) · [RoboReward 论文](https://arxiv.org/abs/2601.00675) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
