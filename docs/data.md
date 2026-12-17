# 数据来源与改编说明

本目录中的媒体用于说明一个可重复的数据质量实验。原始图像和录音由不同作者、在不同时间采集。人物没有一起录制教学短片。内容不含平台视频、用户日志或生产训练数据。

## 署名

- Ethem Alpaydin 与 Cenk Kaynak，*[Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)*，UCI Machine Learning Repository，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。原始 8 × 8 数值网格经灰度转换、缩放及合成后出现在图片、样本和白板短片中。
- Zohar Jackson 等贡献者，*[Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1)*，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。六位说话者的英文数字录音用于语音特征、波形图和示例音轨。录音按样本截取、补齐或封装为 AAC，部分训练副本带轻微扰动。

配对与字幕均由脚本生成，复核台的样本和模型页的白板短片经过重编码。网页内嵌的改编媒体及由它们提取的音视频依 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 提供。再分发这些素材时请保留署名、许可链接和改编说明。本说明只涵盖数据与改编媒体。

## 如何追溯

原始压缩包下载地址及 SHA-256 在 [sources.py](../clipaudit/sources.py) 和 [experiment.json](../results/experiment.json) 中。`fold*.csv` 的 `image_row` 是训练图像行号，`recording` 是来源文件名。`video.json` 使用 UCI 测试集的 `row`、原始音频名、曝光区间和成片校验值。原始数据集整包、模型权重和 llama.cpp 二进制文件不随源码分发。

不得根据带数字的录音文件名、`audit_*` 列或评估集标签构造筛选特征。`corpus.py` 分开保存可观察输入和注入真值。`curate.py` 从图像、音频特征、字幕及参考库计算决策。`experiment.py` 使用真值评分和模拟复核。

