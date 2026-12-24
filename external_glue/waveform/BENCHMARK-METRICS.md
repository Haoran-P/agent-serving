# 六类任务联合测量

SWE、SAB、TAC、BFCL、τ 文本和 HotpotQA 通过各自的原生适配器执行，共用一台专用 vLLM 服务。适配器记录任务边界、客户端模型调用、实际工具调用和原生评分。服务端以同一个请求 ID 关联 HTTP、vLLM 请求时延和 GPU worker 调度步。运行目录保存原始数据，绘图可在服务关闭后重复进行。

## 在当前服务器复现六题

以下命令使用已安装的 Qwen3.6-35B-A3B、A800 和原生任务环境。默认清单把所有题的投放时刻设为零。服务和采样器就绪后，启动器即向线程池提交这些题目，各题独立开始原生流程。每道题一完成自己的基线和分词就可发起首个模型请求，后续请求由模型响应与工具返回驱动。vLLM 根据实际到达的请求组批。

```bash
base=/root/phr/outputs/agent_serving_slo/task-waveform
run_dir=$(mktemp -d /root/phr/outputs/agent_serving_slo/metrics-XXXXXXXX)
python3 "$base/adapters/heavy.py" prepare --run-dir "$run_dir"
python3 "$base/adapters/light_benchmarks.py" prepare --run-root "$run_dir"
python3 "$base/native_manifest.py" "$run_dir"
bash "$base/serve_metrics.sh" "$run_dir" &
svc=$!
until curl -fsS --max-time 2 http://127.0.0.1:18120/health >/dev/null 2>&1; do
  kill -0 "$svc" 2>/dev/null || { wait "$svc"; break; }
  sleep 2
done
python3 "$base/run_agent_metrics.py" "$run_dir"
python3 "$base/collect_agent_metrics.py" "$run_dir"
python3 "$base/service_metrics.py" "$run_dir"
python3 "$base/release_metrics_service.py" "$run_dir"
python3 "$base/adapters/heavy.py" cleanup --run-dir "$run_dir"
```

默认清单中的 `initial_gate` 为 0。做历史同步对照时，可在启动服务前用 `native_manifest.py "$run_dir" --initial-gate` 生成同步清单。服务启动时从清单读取首轮策略并记录到 `serving-policy.json`。提前于清单启动的服务使用自然到达模式。历史图中的实验同步区间保存在原始观测中，可用同一程序重绘。

六题清单由预检结果生成。换任务时，执行器、原生环境、结果文件和清单中的 task ID 应一致。`run_agent_metrics.py` 接受自定义 `manifest.json`，其中每项含唯一 `key`、`benchmark`、`task_id`、`args` 和 `result`。每题保持自己的退出记录，其余任务继续执行。归一化时执行完整性核验，如请求无法关联或用量不一致，保留原始记录并报告核验失败。

SWE 和 SAB 读取准备好的题目资产。TAC 的六题示例自动准备 ownCloud 题，其他已准备的 TAC 服务通过 `adapters/tac_worker_probe.py` 包装原生 worker。τ 的当前入口使用 τ² Retail 文本协议，客服和模拟用户分别记角色。HotpotQA 使用 VIA ReAct 及在线 Wikipedia 检索。BFCL 的预测与实际工具执行分别记录，交互题只计正式求解时的模拟器调用。需要跨题保存状态的评测需沿用原生套件的运行方式。

## 预设题目投放时间

在各 benchmark 的准备脚本生成 `manifest.json` 后、运行 `run_agent_metrics.py` 前，给 `tasks` 中需要定时的条目添加 `offset_s`。单位为秒，可取非负整数或小数。时间零点取自 `run-start.json` 的 `monotonic_ns`，此时模型与采样器均已就绪。省略该字段等价于零。具有相同值的题会在同一目标时刻依次提交，清单可以乱序。前一批是否完成不影响后续投放。

例如，下面给一份准备好的四题 BFCL 清单设置三个投放时刻。对于其他 benchmark，把 `offsets` 的键换成对应题目在清单内的唯一 `key`。

```bash
python3 - "$run_dir/manifest.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
manifest = json.loads(path.read_text())
offsets = {
    "multi_turn_base_108": 1,
    "irrelevance_135": 4,
    "simple_python_306": 4,
    "parallel_127": 8,
}
assert set(offsets) == {task["key"] for task in manifest["tasks"]}
for task in manifest["tasks"]:
    task["offset_s"] = offsets[task["key"]]
path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
PY
```

保持 `initial_gate=0` 即可让各题按自身进度发送模型请求。投放精度受操作系统调度影响。每题的 `*-exit.json` 和汇总的 `task-windows.json` 保存同一单调时钟上的时间戳。

| 字段 | 含义 |
|---|---|
| `planned_ns` | 计划投放时刻，由实验零点与 `offset_s` 算出。 |
| `submitted_ns` | 外层运行器开始向执行器提交该题的时刻，与 `planned_ns` 的差值是实际投放偏差。 |
| `start_ns` | 执行线程即将启动原生任务进程的时刻。 |
| `end_ns` | 原生任务进程返回的时刻，包含该题评分。 |

显式配置时间轴时，导出的逐题 CSV 给出相对零点的 `planned_s`、`submitted_s`、`task_start_s` 和投放偏差 `dispatch_lag_ms`。首个模型请求抵达 vLLM 的时刻另见 `http-requests.jsonl` 中的 `server_arrival_ns`。

## 从数据重绘

`agent-observations.json` 按题和请求保存观测。`gpu-worker-steps.jsonl` 记录每个非空调度步的成员以及分给各成员的 token 位置。`http-requests.jsonl`、`engine-samples.jsonl`、首末 Prometheus 快照与 `gpu-samples.jsonl` 保存在同一目录。原始事件使用同一主机的单调时钟纳秒。显式配置 `offset_s` 的实验使用排程零点，首批任务前的空档也保留在图上。未指定偏移的实验沿用首个原生任务启动时刻作为绘图零点。

```bash
python3 "$base/service_metrics.py" "$run_dir" --window-s 1
python3 "$base/render_waveform.py" "$run_dir"/agent-metrics-*.json -o "$run_dir/from-json.html"
```

HTML 可独立打开。任务表、逐请求表、速率窗口表分别写入以 `agent-tasks-`、`agent-requests-`、`agent-rate-windows-` 开头的时间戳 CSV。点击“定位最多类型同批”可看见真实 worker step 的成员；逐请求悬停显示输入和输出 token、服务端排队时长和 TTFT。

| 指标 | 计量口径 |
|---|---|
| 每题模型用量 | 请求数，以及这些请求的完整输入和新生成输出 token 总和。逐请求表保留每次用量和角色。 |
| 任务时间 | 端到端从运行器启动原生任务计到原生程序退出，含启动与评分。净作答时间从原生 agent 开始计到结束，扣除人为同步和交错评分时段的并集。 |
| 工具等待占比 | agent 因已派发的工具阻塞的墙钟区间取并集，扣除与排除时段的重叠，再除以净作答时间。已观测 0 次调用显示 0，缺失的测量留空。 |
| 逻辑输入到达吞吐 | 窗口内客户端发出的请求携带的完整 prompt token 数除以窗口秒数，含已缓存的历史对话。 |
| 实际 prefill 调度吞吐 | 窗口内 worker 调度的原始 prompt 位置数除以窗口秒数，前缀复用不消耗这些位置，重算会再计。 |
| 新生成输出吞吐 | 引擎 `generation_tokens_total` 的采样增量除以窗口秒数，按计数器报告时刻入窗。相邻窗口受采样、引擎发布周期影响。 |
| 缓存 | 前缀命中率按同窗的命中 token 增量除以查询 token 增量，零查询留空。另采集 KV 池占用率、运行和等待请求数、累计抢占次数。 |
| 请求到达率与完成率 | 按客户端请求起止时刻分别入窗。请求排队时间和服务端 TTFT 读取 vLLM 的逐请求观测，单位毫秒。流式客户端另记录首个可见输出。 |
| Batch 宽度 | 每个非空 worker step 的请求数、调度 token 总数、原始 prompt 位置数和输出位置数。曲线按实际执行步绘制。worker 的开始和结束来自主机调用边界。 |

每个窗口保留计数分子和实际窗口长度，末窗按实际长度换算。`data-path-audit.json` 给出请求归属核验、缓存计数、输入输出总量、混合调度步数及一个同批实例。
