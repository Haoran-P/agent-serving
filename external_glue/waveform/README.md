# 通用任务波形查看器

六类原生 benchmark 共享的 Agent 和 vLLM 探针、并发运行入口、离线导出命令及计量定义见[六类任务联合测量](BENCHMARK-METRICS.md)。

每道任务占一行。长条显示任务的生命周期，行内区间和节点分别表示有起止的活动与单个时刻。每张图使用所有任务共同的零点，保留了各任务之间的到达差和执行交叠。生成的 HTML 可以直接从磁盘用浏览器打开，浏览与交互全部在本机完成。

**本轮 GPU 联合采样。** 双击 `gpu-rerun.html` 打开重新执行的三道题。任务行下方的 GPU 曲线跟随同一时间轴缩放和平移。悬停可查看采样时刻、数值和单位，勾选框可开关各条曲线。`gpu-rerun.json` 是这张图的完整独立数据。Windows 可用 `py -3 render_waveform.py gpu-rerun.json -o my-gpu.html` 重新绘图。

## 打开实测样图

解压后双击 `waveform.html`。图中 3 道题来自 2026 年 11 月 19 日同机执行的 SWE、BFCL 与 τ 文本测试。SWE 的环境准备开始于 0，BFCL 和 τ 分别在约 48.091 s 和 58.255 s 开始。可通过事件列表找到 SWE 的「模型请求 13」，查看其 52.131 s 区间和同时段的另外两项任务。

| 文件 | 用途 |
|---|---|
| `observed-tasks.json` | 独立于图形的实测数据，3 道题、170 段活动和 110 个节点。 |
| `export_observed.py` | 数据源适配器，从这次实验的 SWE、BFCL、τ 原始日志提取时间戳、事件与关联 ID。 |
| `render_waveform.py`、`viewer.html`、`chrome_trace.py` | 通用绘图程序、交互模板、Chrome Trace 格式适配器。绘图程序可跨实验使用。 |
| `waveform.html` | 用上述程序从 `observed-tasks.json` 生成的完整离线样图。 |
| `gpu-window.html`、`gpu-window.trace.json`、`export_gpu_window.py` | 第二份独立实测样例，含同一次 GPU 追踪中的混合 prefill/decode 批次、纯 decode 批次和一次 CUDA kernel 执行。 |
| `format-example.csv` | 自定义输入示例。这里的订单与备份数据是用于说明格式的构造数据，时间单位为毫秒。 |

| 界面操作 | 效果 |
|---|---|
| 按住鼠标左键拖图面 | 左右平移时间，上下平移任务行。 |
| Ctrl + 滚轮 | 在图面以鼠标为中心缩放时间，在左侧任务名称栏缩放行高。工具栏也有两组独立的缩放按钮。 |
| Shift + 拖动 | 框选并放大一段时间。底部概览可拖动窗口及左右边缘，双击图面回到全景。 |
| 悬停或点击节点、区间及其边缘 | 悬停显示名称与相对时间，单击固定详情。重叠事件可通过「查找事件」逐个定位。 |
| 打开数据文件 | 在浏览器里直接切换到其他标准任务 JSON。CSV、Chrome Trace 等可先用命令行生成 HTML。 |

## 用同一个程序绘制另一批数据

在解压目录中使用 Python 3.8 或更高版本，无需安装第三方包。Windows PowerShell 示例：

```powershell
py -3 render_waveform.py observed-tasks.json -o waveform.html
py -3 render_waveform.py format-example.csv --unit ms --title "订单与备份示例" -o my-waveform.html
py -3 render_waveform.py gpu-window.trace.json --title "GPU 批次与 CUDA 执行" -o gpu-window.html
Invoke-Item .\my-waveform.html
```

在 Linux 上把 `py -3` 换成 `python3` 即可。也可以画之前下载的 `qwen-task-timeline-example.trace.json`，按文件实际位置传入路径。原始实验机可通过以下命令从测量日志复现：

```bash
python3 export_observed.py -o observed-tasks.json
python3 render_waveform.py observed-tasks.json -o waveform.html
```

`export_observed.py --help` 列出三种原始日志的路径参数。其他 benchmark 或业务程序既可以直接写下述标准数据，也可以各自编写日志适配器。适配器选择时间节点，查看器根据数据中的分类、轨道和名称绘制。

## 标准 JSON

```json
{
  "schema_version": 1,
  "title": "订单导入",
  "time_unit": "ms",
  "tasks": [
    {
      "id": "job-001",
      "label": "导入订单",
      "start": 1000,
      "end": 1450,
      "events": [
        {"type": "span", "category": "io", "label": "读取文件", "start": 1010, "end": 1190},
        {"type": "marker", "category": "state", "label": "校验完成", "at": 1235}
      ]
    }
  ]
}
```

此例在图中的任务范围为 0–450 ms，节点位于 235 ms。所有任务必须共用同一时钟或已校准的时间基准。纳秒、微秒、毫秒、秒分别写作 `ns`、`us`、`ms`、`s`。各时间字段可传整数或十进制整数字符串，绝对纳秒时间推荐字符串以便跨语言保存。命令行先以整数减去共同起点，再转成相对纳秒。一次视图可精确表示约 104 天内的纳秒时间跨度。

每个任务的 `id` 唯一。任务可只有外框，写作 `"events": []`。任务和区间已知开始、缺少结束时，使用 `"end": null`。同任务内并发执行的事件可以相互重叠。`track` 为可选的子轨道名称。`category` 是自由定义的类型，在顶层可用 `category_labels` 提供显示名。任务和事件都可加 `metadata` 对象，保存请求 ID、角色、状态或 token 数。没有测到时刻的阶段保留在说明中，避免把缺失值填成零。

## CSV 与 Chrome Trace

CSV 支持 UTF-8 和带 BOM 的 UTF-8。每个任务一条 `task` 记录，其他行按 `task_id` 关联，顺序任意。表头必需列为 `type,task_id,label`。其余允许列为 `category,start,end,at,track,metadata`，按数据需要添加。任务记录填 `start,end`，区间记录填 `category,start,end`，节点记录填 `category,at`。`end` 留空表示结束未知。`metadata` 可选，填写遵循 CSV 引号转义规则的 JSON 对象。命令行通过 `--unit` 指定 CSV 单位，默认 ns。

Chrome Trace Event JSON 支持 `traceEvents` 对象或事件数组，亦支持 `.json.gz`。程序读取 `X`、`B/E` 区间及 `i/I/R` 节点，并识别进程和线程名称。每个进程成为一行，各线程成为子轨道，区间取该进程可观测事件的范围。Chrome 格式的 `ts` 和 `dur` 单位是微秒。其他事件相位的计数留在导入数据的元数据中；需要自定义业务任务归属时使用标准 JSON。

## 怎样接入下一次模型实验

外层任务记录到达、交付、评分和最终状态。每次模型调用记录请求 ID，在事件的 `metadata` 中保存轮次、分支和角色。工具执行和外部调用各写实际起止。若已记录设备批次起止及该步请求成员，可把相应的 prefill 块、decode 步写成独立区间，把关键阶段边界写成节点。多个任务可以引用同一批次 ID。GPU 时间与主机时间须先校准至共同基准。

本次三题的数据含 64 次模型请求、57 次工具执行、46 个客户端首个有效输出节点以及 42 个 SWE 客户端末 token 节点。SWE 范围含环境准备和最终测评，BFCL 使用运行起止，τ 使用任务进程起止。服务端只返回耗时的指标保存在请求属性中。本次采集缺少逐请求 GPU prefill/decode 的设备时间戳。

`gpu-window.html` 来自另一次四序列 GPU 采集，显示 CPU 线程和两条 GPU stream。从第一条 CPU 批次标注开始的 214.897565 ms 内，先出现混合 prefill/decode 批次，再出现纯 decode 批次。放大 `_zero_kv_blocks_kernel` 可以看到一次 36.736 µs 的设备执行。此样例有批次与 stream 的关联，缺少每个序列的请求 ID。两张图各自使用本次采集的起点。原始追踪保留在服务器，可用 `python3 export_gpu_window.py -o gpu-window.trace.json` 重新提取。

## 在运行中记录 GPU 并生成曲线

1. 在推理服务器的 Linux 终端上指定实际承载模型的物理 GPU，运行 `python3 sample_gpu.py --gpu 7 --interval 0.5 --output gpu-samples.jsonl`。输出文件使用新路径，采样器会立即逐行保存读数。可用 GPU UUID 代替卡号。
2. 保持采样，运行实验。在任务的标准 JSON 中保存 `metadata.origin_monotonic_ns`，它是相对时间零点对应的主机 `time.monotonic_ns()`。在运行清单 `run-device.json` 保存实际启动机的 `hostname`、`boot_id`、`gpu_uuid`。任务全部结束后停止采样器（Ctrl+C）。
3. 用以下命令核对设备、主机、启动周期，取出任务时间范围内的实测值并绘图。包内的 `rerun-source` 保存本轮合并所用的三个输入。

```bash
python3 merge_gpu_metrics.py rerun-source/task-events.json rerun-source/gpu-samples.jsonl --device rerun-source/run-device.json -o gpu-rerun.json
python3 render_waveform.py gpu-rerun.json -o gpu-rerun.html
```

默认后端通过 NVML 读取显存读写活跃时间占比、GPU 核执行活跃时间占比、功率与显存占用。时间戳取主机读取前后的单调时钟中点。NVML 活跃率来自驱动自身的采样窗口，连续轮询可能读到同一窗口。本轮 A800 运行环境访问 DRAM 字节硬件计数器时返回 `ERR_NVGPUCTRPERM`，因此这张实测图展示百分比、W 和 GiB。各曲线都是同卡所有工作的设备观测值，多个请求并行时共享读数。[NVIDIA 活跃率定义](https://docs.nvidia.com/deploy/nvml-api/structnvmlUtilization__t.html) · [性能计数器权限](https://developer.nvidia.com/ERR_NVGPUCTRPERM)

可用 `--exporter-url` 接入有计数器权限的 Prometheus 端点，按 GPU UUID 读取 DCGM 的 DRAM 接口、SM 或 Tensor 管线活跃周期。若端点还提供真实 HBM 读写字节率与浮点运算率，用 `--rates-config rates.json` 指定其指标名与单位。下面三个名称是可替换的映射示例，须对应采集端实际提供的硬件 gauge。读写与运算值同窗才可计算算术强度；零字节或任一分量缺失时保留空点。默认匹配 `UUID` 和 `window_start_ns`、`window_end_ns` 标签，另可通过 `gpu_label`、`window_start_label`、`window_end_label` 更换名称。横轴是采集器观测时刻，来源窗口标签保存在原始记录里。

```json
{
  "rates": {
    "hbm_read": {"metric": "dram_read_bytes_per_second", "unit": "B/s"},
    "hbm_write": {"metric": "dram_write_bytes_per_second", "unit": "B/s"},
    "flops": {"metric": "device_flops_per_second", "unit": "FLOP/s"}
  }
}
```

其他计量源也可直接写标准 JSON 的可选顶层 `metrics` 数组。每项包含 `id`、`label`、`unit` 和按时间严格递增的 `samples`。采样点写作 `{"at": 1500, "value": 27.5}`，其中 `at` 与任务使用同一时钟和 `time_unit`；缺失值写作 `null`。可选的 `source`、`description` 说明口径，`interval_ns` 表示名义采样间隔（始终以纳秒表示）。曲线区对各系列分别标单位，并在缺采处断开。

## Agent 与 vLLM 指标

对于同一台主机上独占一个推理端点的实测，先导出任务、请求、worker 调度和引擎采样，再聚合。任务类型和数量均取自输入。命令默认使用一秒窗口，可用 `--window-s 0.5` 修改。

```bash
python3 service_metrics.py /path/to/run
python3 render_waveform.py /path/to/run/agent-metrics-YYYYMMDDThhmmssZ.json -o waveform.html
```

输出的 HTML 可离线打开。逐任务表提供模型调用数、用量、工具调用、阻塞占比与耗时。鼠标悬停在模型请求上，可查看该轮输入、输出、服务端第一次排队时间、首 token 延迟与已采集的客户端首 token 延迟。“定位最多类型同批”按该步实际分配到 token 的 benchmark 种类数查找，“定位最宽同批”按实际请求数查找。二者均显示逐请求分配和原始请求 ID。

| 输出 | 内容 |
|---|---|
| `agent-tasks-*.csv` | 每题分数、模型调用、分角色调用数、token 总量和每轮分位数、工具阻塞与耗时。 |
| `agent-requests-*.csv` | 每个实际模型请求的角色、ID、请求边界来源、相对起止时间、用量、排队和首 token 延迟。 |
| `agent-rate-windows-*.csv` | 每个统计窗口的起止、实际秒数、计数与换算后的速率，含前缀查询与命中 token 的分子分母。 |
| `agent-metrics-*.json` | 独立波形数据，含所有任务区间、原始 step 成员、指标曲线和设备身份。 |
| `agent-metrics-*.html` | 自包含交互波形。 |

输入 `agent-observations.json` 含 `tasks` 和 `requests` 数组，按 `benchmark, task_id` 关联。所有 `*_ns` 时间来自同一主机单调时钟。每题提供 `start_ns, end_ns, agent_start_ns, agent_end_ns, status, score`。工具记录存于 `tools` 数组，包含 `name, start_ns, end_ns`，异步非阻塞操作可设 `blocking: false`。`tools: []` 表示完整观测到零次工具，`tools: null` 或 `tools_complete: false` 表示采集不全。人为同步区间放入 `gates`，评分等额外区间放入 `agent_exclusions`。每个请求提供唯一 `request_id`、起止时刻、`role, input_tokens, output_tokens, queue_time_ms, ttft_ms`，可选 `first_token_ns, client_boundary, status`。观测缺失时填 `null`，请求用量不全会将相应的每题总量置空并另存已观测小计。

任务端到端时间覆盖投放至任务结束。净作答时间取 agent 起止区间，扣除其内人为同步、评分等区间的并集。阻塞比例按净作答区间内所有阻塞工具的时间并集计算，并行工具的重叠部分只算一次。每题模型调用与用量包含该题在被测模型上的所有角色，可在请求明细按角色筛选。

`gpu-worker-steps.jsonl` 提供真实 worker 调用的 `step, before_ns, at_ns, tokens_by_request, prefill_by_request`。批宽按该步所有正数分配求和。prompt 位置与输出位置均保留可能的再次调度，物理 prefill 吞吐按原始 prompt 位置计。worker 主机调用区间展示调度覆盖范围，底部逐步散点可查看任一步的确切分配。逻辑输入吞吐在请求发出时计一次完整输入长度。生成吞吐按引擎 `generation_tokens_total` 报告时刻将增量计入相应窗口。引擎按自己的周期发布计数，短窗口可能出现集中跳增。前缀缓存命中率按同窗命中 token 增量除以查询 token 增量，零查询或无采样时留空。KV 池使用率单独绘图。

窗口自首题投放开始，左闭右开，最后一个窗口包含结束点，所有速率均使用该窗实际时长。每个窗口按水平线展示，空值留空。引擎输入为 `engine-samples.jsonl`（每行含单调时刻 `at` 和 `values`），及包围整次负载的 `metrics-initial.prom`、`metrics-final.prom`。没有快照时必须有覆盖两端的完整引擎采样。`run-start.json` 中的 `wall_time_ns` 决定输出文件名。可通过 `gpu-samples.jsonl` 添加现有 NVML 通道，`run-device.json` 提供主机、启动 ID 与设备 UUID。
