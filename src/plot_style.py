r"""
plot_style.py —— 所有图表的统一外观设置

为什么单独放一个文件？
  中文字体设置如果散落在每个脚本里，早晚会漏掉一处、然后中文变成方块。
  统一在这里配置一次，其它脚本 import 即可。

两个必须处理的坑（Windows + 本项目虚拟环境）：
  1. 中文显示：matplotlib 默认字体 DejaVu Sans 不含汉字，必须换成微软雅黑等中文字体；
  2. 负号显示：换成中文字体后负号可能变成方块，需要关掉 unicode_minus。
  3. 后端：本机虚拟环境的 Tcl/Tk 组件不完整，弹窗会报错，所以固定用 Agg
     （只画到文件，不弹窗）——这也正好适合后续 Streamlit 网页显示。
"""

import matplotlib

matplotlib.use("Agg")  # 必须在 import pyplot 之前调用

import matplotlib.pyplot as plt
from matplotlib import font_manager

# 按优先级尝试的中文字体（Windows 上第一个通常就可用）
CJK_FONT_CANDIDATES = [
    "Microsoft YaHei",   # 微软雅黑（Win7+ 自带）
    "SimHei",            # 黑体
    "SimSun",            # 宋体
    "Noto Sans CJK SC",  # Linux 常见
]

_font_ready = False


def setup_chinese_font() -> str:
    """选一个系统里真实存在的中文字体并设置为默认，返回字体名。"""
    global _font_ready
    if _font_ready:
        return plt.rcParams["font.sans-serif"][0]

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in CJK_FONT_CANDIDATES:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            _font_ready = True
            return name

    raise RuntimeError(
        "系统里找不到可用的中文字体，图表中的中文会变成方块。\n"
        f"尝试过的字体：{CJK_FONT_CANDIDATES}"
    )


__all__ = ["plt", "setup_chinese_font"]
