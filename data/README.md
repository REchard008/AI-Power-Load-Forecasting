# 数据来源说明

## 中国住宅智能电表样本

Yan, Z., Xu, S., Guo, X., Yang, J., Liu, P. & Wen, H. (2026). *An electricity smart meter dataset of Chinese households: insights into prosumers*. Figshare, v1. [数据集与引用](https://doi.org/10.6084/m9.figshare.32813615.v1) · [DataCite 许可记录](https://api.datacite.org/dois/10.6084/m9.figshare.32813615.v1) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

原始数据覆盖 15 个匿名低压台区的 2,162 户居民。演示从 T002、T007 选取三户整点记录较完整、负荷水平不同的样本，均为 `label=0`，表示发布方未匹配到光伏安装记录。台区实际地理位置已匿名化。三户是教学样本，无法据此估计全国住户的平均负荷。

| 编号 | 有效整点数 | 缺失整点数 | 全期平均净有功功率（kW） |
|---|---:|---:|---:|
| T002_U036 | 8,760 | 0 | 0.3201 |
| T007_U021 | 8,759 | 1 | 1.2253 |
| T007_U029 | 8,759 | 1 | 0.1583 |

项目将 2025 年 6 月至 2026 年 5 月的原始月表转为 `processed/china_hourly.csv`。首列为北京时间 `datetime`，另外三列各对应一户的整点净有功功率（kW）。正值表示购电，负值表示反送电。读取时只取所选一户，并映射到 `active_power_kw`。法国 UCI 数据按分钟值计算小时平均值，两份数据的采样方式有差异。

每张月表均含 96 个功率字段。三户只在 `P_HH_00` 采样。脚本逐日核对用户标签、有效点数及非整点字段，保留零值与缺测空格。原表用户列名为 `user_id`，对应数据说明中的 `household_id`。

### 可选的原始数据复现步骤

运行页面直接使用附带的 CSV。需要复现提取过程时，在项目根目录执行下列命令。也可从上述 Figshare 页面手动下载同名文件。

```powershell
New-Item -ItemType Directory -Force data\raw
Invoke-WebRequest 'https://ndownloader.figshare.com/files/67448334' -OutFile 'data\raw\Chinese_Household_Smart_Meter_Dataset.zip'
.\.venv\Scripts\python.exe -m pip install openpyxl==3.1.5
.\.venv\Scripts\python.exe -X utf8 src\prepare_china.py
```

脚本校验 Figshare v1 原包 MD5 `3e4b40416552357d62cd06b77939375b`。完整压缩包约 336 MB，生成的文件只保留三户及其时间索引。

## 法国 UCI 住宅数据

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
