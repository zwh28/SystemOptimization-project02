# Apache ECharts 真实工单补测

本研究把 Apache ECharts 公开问题队列作为软件维护工单分流的真实输入。来源为 `apache/echarts` 的 GitHub Issues，固定快照在 `data/real-echarts/issues.json`。其中保留 24 个工单的编号、链接、创建与更新时间、项目标签、标题和正文节选。这些记录由真实用户提交，推理在本机离线重放。原始电商风格模拟工单用于控制变量实验。

2026-12-10 从 GitHub 公开 API 读取得到关闭工单，分别按 `bug` 和 `new-feature` 查询。两类各保留 12 条。取带对应标题前缀且含指定正文段落的记录，排除 PR、显式重复项、重复标题、过短描述与明显安全主题。缺陷使用 Current Behavior 段，功能请求使用 What problem does this feature solve? 段。删除标题中的显式类别前缀，将节选中的链接及邮箱替换为通用标记，去除 HTML 和围栏代码，节选至多 1400 字符。模型只看清理后的标题与正文节选，标签只用于评分。按固定种子打乱。

项目标签用作两分类参照标签。闭合、均衡且采用特定模板的样本是目的性抽样，分类分数仅适用于这批记录。正文保留自然长度，两个测试的输入相同。受控测试固定生成 32 token，每配置五轮。任务测试自然停止，上限 48 token，使用三个种子。batch=1/8 与参考/FLA 组成四组，均使用原研究的模型版本、BF16 与缓存。批大小沿用之前的校准结果。

## 复现

1. 按根目录 README 安装 CUDA/BF16 基础环境、隔离 FLA 环境并下载固定 revision 权重。
2. 保留归档中的 `data/real-echarts/issues.json`，进入 Ubuntu 实验目录。
3. 运行 `bash scripts/run_real_echarts.sh real-echarts-replay`。新名称会创建新的结果目录。传入同一名称可在完整配置与冻结数据匹配时续跑。
4. 查看 `results/real-echarts-replay/audit-and-effects.json`。运行目录保存真实来源对应关系、最终提示和 token ID、每轮汇总、逐请求输出、批次记录、运行路径和 GPU 采样。

原始网页链接用于溯源。复现从已归档的节选快照开始，可离线测量。

## 查看实测结果

2026-12-10 在 RTX 5060 Laptop GPU 上完成四组交叉对照。下表为固定 32 token 的五轮均值和自然停止的三个种子均值。自然停止时以 JSON 对象与项目标签映射完全一致计为命中。

| 配置 | 固定输出 token/s | 自然停止工单/s | 严格匹配 |
|---|---:|---:|---:|
| 逐条参考 | 10.34 | 1.96 | 46/72 |
| 批量参考 | 73.28 | 9.73 | 46/72 |
| 逐条 FLA | 12.01 | 3.02 | 50/72 |
| 批量 FLA | 86.63 | 12.00 | 46/72 |

72 次预测由 24 条工单分别以种子 17、29、43 重放得到。批量 FLA 在 36 次功能请求中只正确识别了 13 次。离线吞吐提升不能解决分类偏差。两类示例可对照 [#21833](https://github.com/apache/echarts/issues/21833) 和 [#21208](https://github.com/apache/echarts/issues/21208)。

无需 GPU 即可审计提交包。在克隆后的项目根目录执行以下命令，使用 Python 3.12 的标准库即可。

```bash
python -m scripts.verify_real_echarts results/real-echarts-20261210
```

检查覆盖 24 条工单的快照哈希、来源映射和标签，32 次运行的请求、分数、计时和算子路径，以及配对加速。逐条预测在 `results/real-echarts-20261210/issue-predictions.csv`。质量模式单独使用 EOS 停止，性能模式的强制续写只用于计时。原始清单的时间为 UTC，GPU 采样时间为北京时间。

