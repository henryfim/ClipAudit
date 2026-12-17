# 可选实验复现

阅读 [入门步骤](../README.md) 后再执行这些实验。随包报告能直接查看全部记录。如需重跑，建议把结果写入 `local/`，保留 `results/` 作为参考。

## Spark SQL 元数据实验

使用 64 位 Java 17 与 PySpark 3.5.7。设置 `JAVA_HOME` 指向本机 JDK，给驱动预留至少 5 GiB 的堆和额外系统内存。Windows 下使用不含特殊字符的工作目录更方便。

```powershell
python -m pip install -r requirements-spark.txt
python -m clipaudit.sparkbench --sizes 1000000 --cores 4 --shuffle 128 --out local/smoke.json
python -m clipaudit.sparkbench --sizes 1000000 10000000 100000000 --cores 4 --shuffle 128 --out local/spark.json
```

`range` 在 JVM 生成整数行，末两个 ID 每十行共享同一内容键。由哈希确定缺失状态和偏斜标签。先按内容键聚合，只要有一份可用就保留，再按标签汇总。脚本检查计数关系，并保存最后一档物理计划。行数必须不小于 1,000 且为 10 的倍数。

固定四线程、32 个源分区、128 个 Shuffle 分区，关闭 AQE。十万行预热后每档运行一次。计时从构造 SQL 到收回聚合结果，不含 JVM 启动。最大档为 1 亿行、9,000 万个不同内容键、1,000 万行重复、3,998,608 行缺失、86,785,672 个可用键。JVM 工作集峰值按 200 毫秒采样。计时受设备、系统负载和缓存影响。

**容量假设**　若媒体量为十进制 1 PB、平均每条 8 MB，则约有 1.25 亿条媒体。每条索引按 512 字节估算，共 64 GB，按每块 256 MiB 向上取整要 239 块。这个值只是索引容量下界。真实规划还需要文件分布、分区倾斜、冗余、解码代价、重试、远程存储和网络吞吐等信息。不能把单机元数据耗时外推为集群读取或解码同等媒体的耗时。

## Qwen3-VL 的本地推理

[模型文件](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/tree/52d6c8ffea26cc873ac5ad116f8631268d7eb503)使用 Q4_K_M 主模型和 Q8_0 视觉投影。将对应的两个 GGUF 文件放入 `models/`。原始权重文件名与 SHA-256 记录在 [vlm.py](../clipaudit/vlm.py) 的 `WEIGHTS` 中。复现前核对实际下载的文件。原运行环境使用 [llama.cpp b13368](https://github.com/ggml-org/llama.cpp/releases/tag/b13368) 的 Vulkan 后端和 RTX 4060 Laptop GPU。

```powershell
Get-FileHash -Algorithm SHA256 -Path .\models\*.gguf
llama-server -m models/Qwen3VL-2B-Instruct-Q4_K_M.gguf --mmproj models/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf --alias Qwen3-VL-2B-Instruct-Q4_K_M --host 127.0.0.1 --port 18876 -ngl 99 -c 2048 -np 1 --threads 4 --no-webui --offline --jinja
```

仅监听本地回环地址。模型加载后，在另一个终端激活同一虚拟环境。服务用完后在第一个终端按 Ctrl+C。解码温度为 0，随机种子为 2027，每条最多输出 12 个 token。不同推理后端、量化、版本或数值舍入可能导致逐例结果不同。

```powershell
python -m clipaudit.vlm --out local/qwen.json
python -m clipaudit.recheck --out local/recheck.json
python -m clipaudit.wording --prior local/recheck.json --out local/wording.json
python -m clipaudit.video --out local/video.json --render-dir local/videos
python -m clipaudit.resize --prior local/video.json --out local/resize.json --render-dir local/videos
```

| 阶段 | 设计 | 原始输出 |
| --- | --- | --- |
| 100 × 2 | 首批，各半正确或错误提示，每张图另做盲测 | [qwen.json](../results/qwen.json) |
| 100 × 3 | 第二批，每张图均做无提示、正确提示、错误提示 | [recheck.json](../results/recheck.json) |
| 140 × 5 | 复用第二批并加入 40 张新图，随机顺序，关闭提示缓存，改变警示措辞 | [wording.json](../results/wording.json) |
| 100 × 2 | 第二批合成 2.4 秒 MP4，比较中间帧和五帧选一 | [video.json](../results/video.json) |
| 100 × 2 | 同一选帧放大至 448 像素，对照无损源图的 448 像素版本 | [resize.json](../results/resize.json) |

五阶段共 1,600 个预测，来自 240 张不同图像。三批图像与主分类测试图像互斥。第二批的 100 张在不同实验中复用，不能把它们当作新增独立样本。提示词和逐项预测可直接在 JSON 中核对。

- 首批盲测 81 / 100、带警示提示 76 / 100。混合两类提示后差异较小，精确 McNemar 双侧 p ≈ 0.180。
- 第二批无提示答对 82 张。带警示时正确字幕组 66、错误字幕组 74。对相同条件复跑 300 项均一致。移除警示后，两组分别答对 97、70 张。新增的 40 张上，两组变化分别为 32 → 40 与 30 → 26。这些是特定措辞的小样本结果，不能断言错误提示普遍有益。
- 短片包含 H.264 与 AAC 流。两条流都会解码，模型输入只有单帧图像和问题。选择规则在 10% 到 90% 取五帧，比较中心区域深色笔迹强度。中间帧 49 / 100，选帧后 60 / 100，改对 12、改错 1。对同一帧放大后 58 / 100，原始无损图放大为 75 / 100。白底深色字是关键假设，黑屏、片头、人物等真实场景需要独立验证。

## 用自己的结果生成整页报告

先将 `results/` 中的文件复制到新建的 `local/full/`，让它保留所有未重跑阶段的参考记录。主实验使用 `--out local/full`，其他实验使用各自对应的 `--out local/full/文件名.json`。有上下游关系的阶段同步修改 `--prior`。最后运行下列命令，`--render-dir` 应对应本轮 `video.json` 的原始 MP4。若只重跑分类，使用 `python -m clipaudit.unpack` 还原的 `media/`。

```powershell
python -m clipaudit.dashboard --cache data --results local/full --render-dir local/videos --out local/my-report.html
```

模板按这个十分类、三折和配对设计组织，改变类别或实验臂时也要同步修改展示逻辑。原结果的逐项检查在 `tests/test_reports.py` 和 `tests/test_offline.py` 中。

