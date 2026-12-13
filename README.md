# 消费级 GPU 上 Qwen3.5-0.8B 推理的瓶颈分析与分层优化

系统优化课程项目二 · 周文皓

[项目二实验报告（PDF）](项目二实验报告.pdf) · [一键复现](#一键复现) · [实验结果](#实验结果) · [真实工单来源](docs/real-echarts.md) · [AI 使用说明](docs/AI_USAGE.md)

在一张 RTX 5060 Laptop GPU 上，离线重放中文客服信息抽取和 Apache ECharts 工单分类，测量批处理、长度分桶与 DeltaNet 算子替换对吞吐量、请求完成时间、显存和输出质量的影响。

## 一键复现

**在配置好 NVIDIA 驱动的 Ubuntu 24.04 或 WSL2 Ubuntu 终端中执行以下命令。** 建议在 Linux 主目录克隆，避免将虚拟环境放在 Windows 挂载盘上。

~~~bash
git clone https://github.com/zwh28/qwen35-inference-optimization.git
cd qwen35-inference-optimization
bash run_all.sh
~~~

克隆后只需运行最后一条命令。默认执行完整实验，先检查归档，再创建虚拟环境、安装指定版本的依赖、下载并校验模型，最后运行两类负载、生成图表并核对结果。首次运行无需手动激活环境、下载数据或提供 GitHub、AI 服务的密钥。

### 运行条件

- Linux x86_64、Bash、Python 3.12、venv、Git、GCC。若 Ubuntu 缺少这些工具，可先执行下面的安装命令。
- 一张支持 BF16 的 NVIDIA GPU，驱动需支持 CUDA 12.8 运行环境。原实验使用约 8 GB 显存，其他设备的可运行批大小和耗时会有差异。运行前确认 `nvidia-smi` 能识别显卡。WSL2 使用 Windows 主机的 NVIDIA 驱动。
- 建议预留 35 GB 以上磁盘空间。首次安装需要访问 PyPI、PyTorch CUDA 软件源及 Hugging Face。模型、缓存与 Python 环境保留在仓库本地，Git 不跟踪这些文件。
- 完整实验包含多轮生成和单独的性能分析，建议预留一整晚。原实验各轮预热与测量合计约 8.3 小时，另需安装、加载和诊断时间，实际耗时取决于硬件和网络。请接通电源、避免系统睡眠和其他 GPU 密集任务。脚本不会修改电源设置。

~~~bash
sudo apt update
sudo apt install -y git python3.12 python3.12-venv python3.12-dev build-essential
nvidia-smi
~~~

### 选择执行范围

| 命令 | 需要 GPU | 完成内容 |
| --- | --- | --- |
| `bash run_all.sh` | 是 | 从安装依赖到完整测量、审计、图表和独立环境两条请求回放 |
| `bash run_all.sh --smoke` | 是 | 每类负载取两条，检查默认推理和真实工单四组配置的实际算子调用 |
| `bash run_all.sh --audit` | 否 | 仅用 Python 标准库运行单元测试、校验文件、核对归档请求并重算加速比 |

只想查验报告数字时可先选 `--audit`，不下载模型。快速测试中批量配置只处理两条请求，不能用来推断满批性能。完整环境和模型都准备好后，可用 `PIP_NO_INDEX=1 HF_HUB_OFFLINE=1 bash run_all.sh` 离线重跑。

## 怎么看输出

每次 GPU 运行都会在 `results/` 下创建带 UTC 时间和进程号的新目录。下表用 `<id>` 表示终端打印的 `run-…` 名称。完整执行结束时会打印 `Full run passed` 和关键文件位置。根目录 PDF 是提交时的原始报告，重新测量只生成新的数据、图表和 Markdown 汇总。

| 路径 | 内容 |
| --- | --- |
| `results/<id>/run.log`、`environment.json` | 运行进度、安装与环境诊断 |
| `results/<id>-calibration/` | 批大小扫描及选择结果 |
| `results/<id>/report/summary.csv`、`report/report.md` | 客服实验逐配置汇总 |
| `results/<id>/profile/`、`kernel-profile/` | 优化前后的 Profiler 时间线、算子表及 CUDA Events |
| `results/<id>/verification/comparison.json`、`audit.json` | 数值检查、请求核对、配对加速和质量差异 |
| `results/<id>/final-report/figures/` | 吞吐、等待、长度和质量对照图 |
| `results/<id>-real/audit-and-effects.json`、`issue-predictions.csv` | 真实工单的配对结果、分类输出与来源链接 |
| `results/<id>/cold-kernel-probe.json`、`reproduction.json` | 首次调用成本与独立环境回放结果 |

每个测量组都有 `manifest.json` 和 `summary.jsonl`。按汇总行的 `artifact` 路径可查阅逐请求输出、批次时间、算子调用和 GPU 采样。若出现显存不足，检查对应轮次的状态和日志，释放本机其他 GPU 负载后重新运行。若模型校验失败，移走报错指出的损坏文件再重试。

## 实验设计

**固定条件**　[Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) 的文本模型，全 GPU、BF16、推理缓存、关闭思考模式。PyTorch 2.10.0+cu128、Transformers 5.22.2、Triton 3.6.0。基础环境与 FLA 0.6.0 环境分开，后者共享基础依赖。逐文件 SHA-256 见 [模型与数据清单](data/prepared_manifest.json)。

| 负载 | 样本和任务 | 固定输出性能测试 | 自然停止质量测试 |
| --- | --- | --- | --- |
| 模拟中文客服工单 | 24 条校准，120 条正式，从描述抽取类别、产品、问题现象和紧急程度 | 128、512、1024 三档输入各 40 条，生成 128 token | 最多 256 token，统计 JSON 解析、字段准确率和整条匹配率 |
| 真实软件维护工单 | [24 条 ECharts Issues](data/real-echarts/issues.json)，根据标题和正文节选区分缺陷与功能请求 | 保留自然输入，生成 32 token | 最多 48 token，以项目标签核对 JSON 分类 |

1. **应用层。** 逐条推理建立 V0。只用校准集扫描批大小 1、2、4、8，比较原序组批 V1 和按输入长度排序组批 V2。分桶减少批内填充，但未在校准集稳定胜出，原实验的交叉对照选用批大小 8、不排序。[查看应用层示意图](docs/application.png)
2. **算子层。** 先测量预填充与逐 token 解码。原实验的 CUDA Events 显示 DeltaNet 更新占所测区间约 33%。保留标准注意力 SDPA，将 18 层线性注意力的分块及递归更新从 Transformers 参考实现切换到 [FLA](https://github.com/fla-org/flash-linear-attention)，用运行时调用记录核实执行路径。[查看算子层示意图](docs/kernel.png)
3. **交叉验证。** 逐条或批量分别搭配参考实现或 FLA。每配置预热至少 3 批，性能测试交错执行 5 轮，质量测试使用种子 17、29、43。端到端计时包括分词、传输、生成和解码，计时边界同步 GPU。单独测量加载、首次调用和性能分析。请求完成时间从所有离线任务就绪起算，包含排队。
4. **跨设备重跑。** 客服实验重新校准。若本机分析指向其他热点，脚本保留 `candidate.json` 和提示，仍执行原研究的 FLA 对照。真实工单固定批大小 1 和 8，便于与报告比较。最后在独立基础环境中对两条客服请求逐 token 核对。

## 实验结果

下表为原实验固定输出下每轮吞吐量之比的几何平均值。每列均相对于该负载的逐条参考实现，数字来自各自的五轮交叉对照。

| 应用调度 | DeltaNet 实现 | [客服抽取](results/study-v2-01/audit.json) | [真实工单](results/real-echarts-20261210/audit-and-effects.json) |
| --- | --- | ---: | ---: |
| 逐条 | 参考 | 1.00× | 1.00× |
| 批量 | 参考 | 7.21× | 7.08× |
| 逐条 | FLA | 1.18× | 1.16× |
| 批量 | FLA | 7.77× | 8.35× |

**吞吐与质量需要一起判断。** 客服抽取中，批量 FLA 相对批量参考实现的额外加速约 1.08×，配对区间覆盖 1，字段准确率降低 3.47 个百分点。真实工单中，批量 FLA 严格匹配 46/72，功能请求只命中 13/36。72 次预测来自 24 条工单的三个种子。以上结果仅描述本机和这批数据。

## 仓库结构与复现边界

- [qwenbench/](qwenbench/) 包含推理、计时、采样、分析和核验逻辑。[scripts/](scripts/) 负责环境准备、分阶段执行和结果汇总。[tests/](tests/) 包含计数、缓存、异常恢复等测试。
- [configs/](configs/) 保存参数。[基础环境](environment.base.lock.txt) 和 [算子环境](environment.kernels.lock.txt) 分别锁定版本。模型权重由脚本按固定版本下载。
- [data/](data/) 保留模拟工单、标准答案、分词结果和真实工单快照。模拟数据做过规则一致性检查，人工逐条核验状态见 [manifest.json](data/manifest.json)。真实负载从公开快照离线回放，不依赖实时 GitHub API。
- [results/](results/) 保留测量记录、[客服汇总表](results/study-v2-01/report-corrected/summary.csv)、[真实工单预测](results/real-echarts-20261210/issue-predictions.csv) 和图表。一次系统睡眠影响的配对轮次已整组补测，[原始记录与替换说明](results/study-v2-01/measurement-replacement.json) 一并保留。公开环境清单移除了设备唯一标识和本机路径，完整 Profiler 时间线可在本地重跑生成。
- [技术资料](docs/references.md) 和 [AI 辅助记录](docs/AI_USAGE.md) 说明依据与工具使用范围。数值一致性测试不构成形式化证明。
