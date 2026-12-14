# 数据来源说明

## 本项目使用的数据集

**名称**：Individual Household Electric Power Consumption（单户家庭用电量）

**发布方**：UCI Machine Learning Repository（加州大学欧文分校机器学习库）

**原始地址**：https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

**直接下载链接**（19.7 MB 压缩包）：
https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip

**许可协议**：CC BY 4.0（知识共享 署名 4.0 国际）
https://creativecommons.org/licenses/by/4.0/

**建议引用格式**：

> Hebrail, G. & Berard, A. (2006). Individual Household Electric Power
> Consumption [Dataset]. UCI Machine Learning Repository.
> https://doi.org/10.24432/C58K54

---

## 数据集内容

| 项目 | 说明 |
|---|---|
| 采集地点 | 法国 Sceaux（巴黎以南 7 公里）的一户住宅 |
| 时间范围 | 2006-12-16 17:24:00 至 2010-11-26 21:02:00（约 47 个月） |
| 采样频率 | **1 分钟** |
| 记录数 | 2,075,259 条 |
| 文件格式 | 分号 `;` 分隔的 txt，UTF-8/ASCII |
| 缺失值标记 | **`?`**（注意：不是空字符串） |
| 缺失比例 | 约 1.25% |

### 字段说明

| 原始列名 | 本项目列名 | 含义 | 单位 |
|---|---|---|---|
| Date | — | 日期 `dd/mm/yyyy` | — |
| Time | — | 时间 `hh:mm:ss` | — |
| Global_active_power | `active_power_kw` | 家庭总有功功率（**预测目标**） | kW |
| Global_reactive_power | `reactive_power_kw` | 家庭总无功功率 | kW |
| Voltage | `voltage_v` | 电压 | V |
| Global_intensity | `intensity_a` | 电流 | A |
| Sub_metering_1 | `kitchen_wh` | 厨房（洗碗机、烤箱、微波炉） | Wh |
| Sub_metering_2 | `laundry_wh` | 洗衣房（洗衣机、烘干机、冰箱、照明） | Wh |
| Sub_metering_3 | `water_heater_ac_wh` | 电热水器与空调 | Wh |

---

## ⚠️ 重要声明：这不是电网负荷数据

这是**法国一个普通家庭的单户用电数据**，不是国家电网某个区域或省级电网的总负荷。

因此：

- 本项目应准确描述为「**家庭用电负荷时间序列预测实验**」；
- **不得**在任何文档、答辩或简历中把它说成「区域电网负荷预测」或「省级电网负荷预测」；
- 两者在数据规模、波动规律和业务含义上完全不同，夸大表述属于学术不端。

---

## 本地获取方式

1. 下载压缩包，解压得到 `household_power_consumption.txt`（126.8 MB）；
2. 放到本目录下的 `data/raw/` 目录，最终路径为：

```
data/raw/household_power_consumption.txt
```

3. 运行：

```powershell
.\.venv\Scripts\python.exe src\data_loader.py
```

脚本会在 `data/processed/` 生成小时级数据 `hourly_load.csv`，在 `outputs/` 生成历史曲线图。

---

## 为什么原始数据不提交到 Git 仓库

1. **体积**：原始 txt 有 126.8 MB，远超 GitHub 建议的仓库体积，会让克隆变得极慢；
2. **许可**：CC BY 4.0 允许再分发（需署名），但没必要把 127 MB 文件塞进仓库——
   保留官方下载链接是更清晰、更符合学术惯例的做法；
3. **可复现性**：数据来源、字段含义、处理步骤都写在文档里，任何人按上述链接即可获得**完全相同**的原始数据。

`.gitignore` 中已排除 `data/raw/` 和 `*.zip`，防止误提交。

`data/processed/hourly_load.csv`（约 3.7 MB）是由原始数据**确定性生成**的中间结果，
已随仓库提供，供页面演示与训练使用。
