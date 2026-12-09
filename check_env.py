r"""
环境自检脚本（阶段 0 验收用）

作用：确认四个问题
  1. 当前用的是不是项目虚拟环境里的 Python？
  2. pandas / numpy / scikit-learn / matplotlib 能不能正常导入？
  3. 中文字体能不能正常显示（后面画图要用）？
  4. 能不能把图保存成文件（后面输出结果图要用）？

运行方式（在项目目录下）：
  .\.venv\Scripts\python.exe check_env.py

预期结果：终端打印版本号，并在 outputs 文件夹里生成一张测试图。
"""

import sys
from pathlib import Path

print("=" * 56)
print("1. Python 解释器信息")
print("=" * 56)
print(f"版本    : {sys.version.split()[0]}")
print(f"路径    : {sys.executable}")
print(f"虚拟环境: {sys.prefix != sys.base_prefix}")

print()
print("=" * 56)
print("2. 依赖包版本")
print("=" * 56)
import numpy as np
import pandas as pd
import sklearn
import matplotlib

# 重要：本项目所有图一律「保存成 PNG 文件」，不弹出桌面窗口。
# 原因有两个：
#   1) 本机虚拟环境的 Tcl/Tk 组件路径不完整，弹窗会直接报错（系统 Python 则正常）；
#   2) 后面要用 Streamlit 在浏览器里显示图表，本来也不需要桌面窗口。
# Agg 是 matplotlib 的「只画到内存/文件」后端，既快又不会弹窗。
matplotlib.use("Agg")

print(f"numpy        : {np.__version__}")
print(f"pandas       : {pd.__version__}")
print(f"scikit-learn : {sklearn.__version__}")
print(f"matplotlib   : {matplotlib.__version__}")

print()
print("=" * 56)
print("3. 功能小测试")
print("=" * 56)

# --- 测试 pandas：构造一张小表并做一次时间聚合 ---
idx = pd.date_range("2024-01-01", periods=24, freq="h")
df = pd.DataFrame({"load_kw": np.arange(24, dtype=float)}, index=idx)
print(f"pandas   : 生成 {len(df)} 行时间序列，按 6 小时聚合后得到 {len(df.resample('6h').mean())} 行")

# --- 测试 scikit-learn：用极小的数据训练一个模型 ---
from sklearn.ensemble import RandomForestRegressor

X = np.arange(100, dtype=float).reshape(-1, 1)
y = 2 * X.ravel() + 1
model = RandomForestRegressor(n_estimators=10, random_state=0).fit(X, y)
print(f"sklearn  : 小模型训练完成，训练集 R² = {model.score(X, y):.4f}")

# --- 测试 matplotlib：中文 + 保存图片 ---
import matplotlib.pyplot as plt

# Windows 上常用中文字体，按优先级尝试
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示为方块的问题

out_dir = Path(__file__).parent / "outputs"
out_dir.mkdir(exist_ok=True)
png_path = out_dir / "env_check.png"

fig, ax = plt.subplots(figsize=(7, 3.2), dpi=120)
ax.plot(df.index, df["load_kw"], marker="o", markersize=3, linewidth=1.5)
ax.set_title("环境自检：中文标题与负号显示测试")
ax.set_xlabel("时间")
ax.set_ylabel("负荷（kW）")
ax.grid(alpha=0.3)
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(png_path)
plt.close(fig)

print(f"matplotlib: 图片已保存 -> {png_path}")

print()
print("=" * 56)
print("环境自检通过：可以进入阶段 1（数据导入与清洗）")
print("=" * 56)
