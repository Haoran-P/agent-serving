# SAB 跨模型运行

独立测评入口是本目录的 `runner.py`。该入口和混合投放中的 SAB 适配器共用题目清单、离线运行环境及确定性评分器。部署在这台服务器上的文件可直接使用。候选程序执行时离线运行。

当前部署的实测记录见[跨模型环境验收](regression/验收结果.md)。

## 启动和续跑

在本机兼容 OpenAI 的聊天服务上加载待测模型后，使用服务公布的模型 ID。下例的服务端口是 18120。若服务地址固定，更换模型时只改 `--model`。

```bash
python3 /root/phr/sab/runner.py --model Qwen3.6-35B-A3B --endpoint http://127.0.0.1:18120/v1/chat/completions
```

默认每次新建带时间戳与模型名的 `runs/` 子目录，运行 101 道题、3 条路径。每条路径允许初次提交及 10 次修改，连续两次生成相同程序时早停。每条路径的选取遵循公开执行反馈。若想小规模检查，可以添加 `--ids 53 79 80 94 --paths 1`。完整官方列表中的第 78 题为既有范围例外。

用相同命令再加 `--run-dir /绝对路径/原运行目录` 可继续中断的实验。同一目录核对模型标识、服务公布的检查点信息、协议、代码和环境身份，防止混入另一模型或旧评分器的结果。独立运行需要本机具备原实验使用的 chroot 和降权权限。混合及自然投放继续使用原适配器的投放与采集脚本，新准备的 SAB 题目自动使用共享环境。混合负载的波形适配器继续使用有确定性评分器的题目，独立入口覆盖维护题单中的 101 题。

## 数据与判分

- `runtime.py` 固定本次使用的环境目录和 SHA-256 指纹。该目录保存固定版本的 Python、科学计算包、原生动态库、离线地图数据、隔离执行程序和内容指纹。每个实验创建独立工作目录，准备时校验环境，每次评分快速复核。每个程序的地址空间为 6 GiB，CPU 预算为 90 秒，墙钟上限为 110 秒。单文件上限为 128 MiB，允许栅格中间文件和高分辨率图像。程序可在自己的工作目录创建临时数据库，也可在输入旁写地理数据的配套文件。候选程序可按题面使用短路径 `数据集名/文件`，也可使用完整路径 `benchmark/datasets/数据集名/文件`，两者指向同一份只读的本题输入。
- `catalog-data/` 保存 101 道题的公开请求、输入/输出约定、确定性评分程序及独立视觉参考。514 个资产按 SHA-256 登记。本机的 `/root/benchmark_verified.zip` 可用于恢复匹配版本的缺失资产。候选程序只收到该题的公开输入。第 40、41 题会询问服务的分词接口，按实际输入与输出预算检查可用上下文。能实测出容量不足时，该题记为未完成，同批其他题继续。服务未公开分词结果时会记录这一限制。
- `summary.json` 列出每条路径选中的最终提交。确定性题使用原评分脚本。第 29 题已知的官方比较规则缺陷仍采用官方口径。视觉题记录必需图件、对应参考和阈值，等待视觉评审。程序错误、无有效提交与评分基础设施异常有独立状态。基础设施异常可以在同一运行目录重试。

## 回归检查

下列命令在临时工作目录复验，用于更换运行环境版本后核对。

```bash
python3 /root/phr/sab/verify_runtime.py
python3 /root/phr/sab/grade-controls/check.py
python3 /root/phr/sab/regression/workspace.py --report /tmp/sab-workspace.json
python3 /root/phr/sab/regression/raster_replay.py --report /tmp/sab-raster.json
python3 /root/phr/sab/regression/selected_package_replay.py --output-dir /tmp/sab-selected-replay
python3 /root/phr/sab/regression/optional_attempts.py --report /tmp/sab-previous-imports.json
python3 /root/phr/sab/regression/model_switch.py --report /tmp/sab-model-switch.json
python3 /root/phr/sab/regression/mixed_adapter.py --report /tmp/sab-mixed-adapter.json
```

跨模型回归使用两种服务模型标识和固定回复，实际执行第 53、79、80、94 题的历史程序。这项检查专门隔离环境变化的影响。历史依赖回归覆盖此前出现过缺包的 23 个模块，并原样重放 8 份报错代码。固化的发行包版本列在环境目录中的 `installed-packages.json`。历史程序保留原始代码哈希，固定程序重放得到的图件可供后续视觉评审。离线环境包含 Cartopy 常用地图和 OGGM 初始化样例。依赖在线瓦片服务的代码仍需要改用本地数据。新模型自行选用清单之外的库、输出超长或生成错误代码，仍可能使个别提交失败。
