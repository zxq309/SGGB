# 研究改动入口（SGGB / CDG / DAS）

本仓库在 stock YOLO26 上加了三点研究改动，**默认全关 = 逐比特复现 baseline**。

- 设计说明（为什么、撞点地图、引用）：`docs_md/DESIGN_three_point.md`
- 执行方案（4090 逐步照做、消融网格、协议）：`docs_md/EXECUTION_three_point.md`
- 改动清单 / 开关 / 安装 / 验证：`docs_md/SGGB_PATCH_NOTES.md`

## 30 秒上手
```bash
pip install -e .
pytest -q tests/test_cdg_math.py          # 验证 CDG 数学（CPU 秒过）
export SGGB_LAMBDA=0.5 CDG_BETA=0.5 DAS_W=0.1   # 开三点；全 =0 则 baseline
# 首次带 CDG 训练先 amp=False 验证一轮
```

⚠️ 本仓库由 AI 改，**无 GPU/数据、未验证任何涨点**。交付=可跑代码+脚本+论文模板；涨没涨需在 4090 上按执行方案重跑确认。
