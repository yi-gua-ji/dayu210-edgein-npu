# DAYU210 端侧多模态 NPU 助手

在 DAYU210（RK3588S）上自研的 EdgeIn-Omni-2B 推理引擎，替代 RKLLM。
能读模型任意中间层，并据此在说话时做实时语义决策。

## 现在能做什么

- 文本推理：约 114 tok/s（单核 NPU，4 线程）；逐 token 生成约 9 tok/s。
- 任意中间层特征：可读取决策层与 Talker 层，已与官方数值对齐。
- 语义决策：从真实语音判断「回答 / 继续听 / 忽略」，约 100 ms 出结果；无需生成时可跳过词表投影。
- 实时双工：PC 麦克风 → 板端声学状态 → 决策 → PC 语音朗读，已端到端跑通。

## 跑起来

```bash
# 板端（DAYU210）
./lib/ld-linux-aarch64.so.1 --library-path ./lib ./e4b/e4b_model ./e4b bench 256 256

# PC 实时双工（需先 hdc fport tcp:9000 tcp:9000）
python src/e76_pc_duplex.py --selftest     # 检查音频特征
python src/e76_pc_duplex.py --tts          # 语音决策 + 朗读
```

## 已知问题

RKNPU 0.9.8 在多核并发下偶发数值错误，目前用单核规避；
最小复现与 Rockchip 反馈材料见 `docs/rockchip-issue-draft.md`。

## 更多

各阶段实验数据、设计说明与问题记录都在 `docs/`：
- `docs/optimization-roadmap.html` — 优化路径可视化
- `docs/npu-utilization-explainer.html` — NPU 利用率讲解
- `docs/e7-7-official-state-input.md` — 最新声学决策链路
