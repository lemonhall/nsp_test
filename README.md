
# NSP (Next State Prediction) Demo

这是一个“下一个状态预测”（NSP）的最小可运行工程：

- 输入：离散的行为/状态序列（token ids）
- 输出：预测下一步状态 $s_{t+1}$
- 模型：带因果掩码的 Transformer（用历史状态预测下一状态）
- 数据：内置合成“人类行为”序列生成器（方便你没有真实数据也能先跑通）

## 环境

- Python 3.12
- 使用 `uv` 管理依赖/虚拟环境

## 安装依赖

建议先用 CPU 跑通；后续你要用 NV 卡再换 CUDA 版 PyTorch。

```powershell
cd e:\development\nsp_test

# 安装 PyTorch（默认从 PyPI 拉取，已在 Python 3.12 下验证可用）
uv add torch

# 安装本项目为 editable（让 src/ 下的包可 import）
uv pip install -e .
```

如果你要装 CUDA 版 PyTorch：按 PyTorch 官方安装命令替换 `uv add torch` 即可。

## 训练

```powershell
uv run python -m nsp_test.train --epochs 5 --run-name demo
```

训练产物在 `artifacts/demo/`：

- `model.pt`：模型权重
- `config.json`：配置
- `metrics.jsonl`：每个 epoch 的验证集指标

## 推理

用一段状态上下文预测下一步：

```powershell
uv run python -m nsp_test.infer --ckpt artifacts/demo/model.pt --context 1,2,3,4,5
```

## 备注

- 这里的“状态”用离散 id 表示（0..V-1）。真实场景里你可以把行为（点击/停留/购买…）映射成 token。
- 如果你未来想接真实数据：只需要把你自己的 (N,T) 的整型序列喂给 `NextStateDataset` 即可。

---

> **License notice (2026-12-20):** this repository is licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** — see [LICENSE](LICENSE). It supersedes earlier license statements in this README. Third-party components keep their original licenses. Upstream license: https://github.com/the-shop/mitnc
