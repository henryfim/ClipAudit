# ClipAudit · 多模态数据质检与评测

[在线演示](https://henryfim.github.io/ClipAudit/)　·　[样本复核](https://henryfim.github.io/ClipAudit/#review)　·　[抽帧与字幕](https://henryfim.github.io/ClipAudit/#model)　·　[数据与许可](docs/data.md)

第一条样本 F1-0021 里，写的是 3，读的也是 3，字幕却是 9。下一条正相反，原字幕 1 没有错，画面和语音模型却都判成了 9。两条一起看，就能看出自动筛查为什么还需要人工复核。

[![ClipAudit 交互实验，点击进入演示](docs/preview.webp)](https://henryfim.github.io/ClipAudit/)

网页无需登录。也可以下载 [离线版 HTML](https://raw.githubusercontent.com/henryfim/ClipAudit/main/ClipAudit.html)，保存后用 Edge 或 Chrome 打开。

## 实验结果

| 实验 | 结果 | 记录 |
| --- | --- | --- |
| 去重 | 完整样本中找回 658 / 665 个重复对，漏 7 对，未观察到误合并 | [逐项清单示例](results/fold1.csv) · [质量报告](results/experiment.json) |
| 分类 | 三折平均 Macro-F1 从 0.768 到 0.944。相邻步骤中，隔离错字幕贡献的变化最大 | [实验脚本](clipaudit/experiment.py) |
| 抽帧 | 100 段合成短片上，五帧选一把答对数从 49 提到 60。放大同一帧后为 58 | [逐片预测](results/video.json) · [尺寸对照](results/resize.json) |
| Spark SQL | 本机 PySpark 四线程处理 1 亿行合成元数据，预热后单次实测 57.61 秒 | [计时和计数](results/spark.json) · [执行计划](results/spark.plan.txt) |

本项目借助 Codex 编写和验证。图像与声音来自不同公开数据集，配对、字幕和视频场景由程序生成。分类实验使用逻辑回归，视觉语言模型仅做本地推理。所有分数限于给定数据与协议。Spark 的计时只覆盖单机元数据实验，PB 级部分仅做索引容量估算。

## 浏览样本

1. 首页显示原始的 8 × 8 像素。点「看视频帧」切换到短片画面。人声和整段波形共用原片时间轴，可以拖动播放头，或用空格播放、左右键换样本。
2. 「模型对照」里可以单独查看改对的 12 段和改错的 1 段。选中候选帧可定位原片。字幕实验可切换 100 张原样本和 40 张新图。
3. 「Spark SQL」展示实测计数和耗时。下面的容量估算只涉及索引。
4. 清单在 `results/fold*.csv` 中，按样本编号可以查到来源、预测、复核优先级与处置。

网页包含 17 个选取的复核示例和 100 段抽帧实验短片。示例刻意覆盖不同情况，不能用这 17 条估算总体误差。浏览器在允许时用本地存储保留标签，换浏览器或移动文件前请导出 JSON。页面不向服务器提交你的复核选择。

## 从记录到复现

在解压后的 `ClipAudit` 目录运行。已在 Windows、64 位 CPython 3.12 上验证。可视化报告本身不需要 Python、显卡或 Java。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python -m clipaudit.unpack
```

Linux / macOS 可用 `source .venv/bin/activate`。离线测试复核逐折清单、混淆矩阵、视频对照、复核边界和汇总计数。未设置 `CLIPAUDIT_DATA` 时会跳过一项原始数据来源检查。`unpack` 校验网页中 100 段视频的 SHA-256 和大小，再恢复到 `media/`。已有不同内容的同名文件会触发保护。

### 重跑清洗、训练与评估

```powershell
python -m clipaudit.experiment --cache data --out local/replay
$env:CLIPAUDIT_DATA=(Resolve-Path data).Path
python -m pytest -q
python -m clipaudit.dashboard --cache data --results results --render-dir media --out local/report.html
```

首次加载需要下载两个固定版本的公开压缩包，脚本核对 SHA-256。也可以按 [来源清单](clipaudit/sources.py) 把 `optdigits.zip` 和 `fsdd.zip` 放进 `data/`。此后读取本地缓存。`local/replay` 保留新结果，`results` 仍是随包的参考记录。上面最后一行使用参考记录和恢复的原视频重建网页，避免不同编码器造成 MP4 哈希漂移。

### 从浏览器的复核记录重训

在「复核台」保留或修正一条字幕，点击「导出 JSON」，把下载的文件放在项目根目录，执行以下命令。

```powershell
python -m clipaudit.feedback --labels clipaudit-reviews.json --out local/feedback.json
```

也可以直接运行 `python -m clipaudit.feedback --labels examples/review.json --out local/example.json`，并与 [单条修正参考结果](examples/feedback.json) 比较。

脚本检查三份清单的联合摘要、样本、来源与标签范围。两组都对去重后的代表样本做长尾加权，只改变被复核的标签。这个对照与先隔离再加权的主实验分开。只改 F1-0021 从 9 到 3 时，第一折的 Macro-F1 由 0.84943 变为 0.84569，另两折不变。纠正单条标签也可能使全局分数下降。

## 实验设计

| 固定分类器，逐步改变训练集 | 视听 Macro-F1 | 视听少数类召回 | 纯音频 Macro-F1 |
| --- | ---: | ---: | ---: |
| 所有完整记录 | 0.768 | 71.1% | 0.620 |
| 每组保留一个代表 | 0.781 | 71.3% | 0.633 |
| 再隔离疑似错字幕 | 0.931 | 82.9% | 0.714 |
| 再做逆平方根加权 | 0.944 | 86.9% | 0.736 |

- **拆分**　原始数据为 5,620 张数字图和 3,000 份真人读音。每折留出两位说话者，图像沿用原始书写者划分，每个数字测试 50 组。三折测试使用 1,500 组互不重复的图音来源。训练侧有 320 条可信参考样本 / 折，另外构造长尾分布，注入缺失、字幕错误、完全重复和近似重复。参考样本是筛选所需的监督成本。
- **去重**　对图像与 PCM 做 SHA-256。近似项先用 32 位 DCT 指纹分四段召回，再同时要求图像余弦相似度 ≥ 0.985、语音 MFCC 特征余弦相似度 ≥ 0.995。并查集合并后选与字幕一致性较高的代表。高频桶的比较成本和传递合并风险仍需控制。
- **判错**　像素特征 64 维，语音特征 104 维。两套参考分类器都指向同一其他类别，且各自最高概率达到 0.55 和 0.40 时隔离。每个阶段的三折累计记录数为 3,381 → 3,207 → 2,549 → 2,226。筛出 323 条，命中 321 条，误报 2 条，漏报 51 条。只在评估或模拟纠错阶段使用注入真值。
- **分类**　保持特征变换与逻辑回归参数不变。少数类定义为 7、8、9，权重按类别频数的负二分之一次方设置并归一到均值 1。纯音频在隔离后少数类召回从 60.0% 降至 58.4%，说明只看总体指标会漏掉局部回退。
- **检索与聚类**　以十类预测概率作为共享表示。每张测试图排除配对录音后检索 499 段语音，其中同类 49 条。三折同类 Hit@1 平均 85.9%。K-Means 的平均 NMI 约 0.980，特征利用了有标签参考集，不能解读成无监督发现开放语义。
- **固定预算复核**　每折选 32 条，按跨模态分歧和置信度排序，再用注入真值模拟复核。三折合计命中 96 / 96，均匀抽样 20 次平均命中 13.1 条。这是可控噪声下的模拟结果。实际复核入口接收浏览器导出的人工选择。

## 深入复现

- [模型配置、提示词对照、抽帧与 Spark](docs/reproduce.md)
- [数据署名与再利用范围](docs/data.md)
- 模块入口依次为 `sources.py`、`corpus.py`、`curate.py`、`experiment.py`。`dashboard.py` 将 `web/` 中的模板和实测记录打包，`feedback.py` 应用人工反馈。`tests/` 下有数据划分、隔离策略和记录一致性检查。

## 网页文件

`ClipAudit.html` 是离线版，`docs/index.html` 是同一文件的 GitHub Pages 副本。用 `clipaudit.dashboard` 重建报告后，确认实测记录与素材一致，再同步两个文件。
