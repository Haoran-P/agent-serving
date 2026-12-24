# `JITServe` 复现与六场景模块消融实验 —— 代码评审导航指南（Codex Review Guide）

本仓库整合了 **Layer-1 多引擎 Agent Serving 评测基准主框架（`bench/`）** 与 **Layer-2 + `vLLM V1` 内核级 `JITServe`（`arXiv:2504.20068`, `UIUC-MLSys/JITServe`）原汁原味复现及单变量模块消融实现（`jitserve_ablation/`）**，供端到端跨层代码审查。

## 1. 目录拓扑与真实运行挂载链路（1:1 对应超算实验环境）

```text
agent-serving/
├── bench/                                    # [Layer-1 只读主框架] 多引擎回放、网关与 4-Way 审计核心
│   ├── gateway/                              # HTTP 调度网关与 SchedulingPolicy 协议基类
│   ├── harness/adapters/base.py              # VllmEngineAdapter.build_launch_cmd_and_env（内核钩子挂载点）
│   ├── probes/vllm_shim/sitecustomize.py     # L1 原生跨引擎回放钩子（被 jitserve_vllm_shim 链式加载）
│   └── replay/orchestrator.py                # 严格 4-Way 数据通路审计与 replay_moe 专家路由一致性校验
├── jitserve_ablation/                        # [JITServe 复现与模块消融完整运行树 — 与集群 scripts/ 1:1 一致]
│   ├── run_jitserve_ablation_worker.sh       # 单卡工作节点入口（参数开关、6 核隔离与 check_gate 内核落盘硬门禁）
│   ├── run_m3p_l2_replay_wrapper.py          # 非侵入式 L2 包装器（在 VllmEngineAdapter 首部注入 jitserve_vllm_shim）
│   ├── jitserve_4gpu_dispatcher.py           # 8×A800 跨物理母机（M5 独占母机防干扰）自动总控调度器
│   ├── cgroup_cpu_monitor.py                 # 容器 cgroup CPU 利用率与限流采样器
│   ├── m3p_sitecustomize/sitecustomize.py    # 高并发沙箱 RLIMIT_NOFILE 与长连接超时地板保护
│   ├── jitserve_vllm_shim/sitecustomize.py   # 注入 vLLM EngineCore 子进程的内核调度钩子（与 vllm_kernel_shim.py 同源）
│   └── jitserve_ext/                         # JITServe 核心算法包
│       ├── offline_calibration.py            # 离线 32 树 QRF + 32-Medoids 模式图构建（严格剔除 120 张测试表全部 1,447 题）
│       ├── priors_qwen36_vanilla.json        # 零测试集泄漏、零家族标签、零外部工具耗时的纯净离线先验模型
│       ├── analyzer.py                       # 在线分位数长度预测（q=0.95）、模式图剩余耗时匹配与 SLO Tracker
│       ├── gmax_scheduler.py                 # 官方 1:8 全长收益密度、平滑 ratio^100 衰减与 GMAX 选批器
│       ├── policy.py                         # JITServePolicy（含 4 模块独立消融开关）与 UrgentEDFKernelPolicy
│       ├── vllm_kernel_shim.py               # vLLM V1 Scheduler.schedule 逐迭代钩子（gmax_window=32、Algorithm 1 同长滑窗、每 50 步复查暂停与落盘证明）
│       ├── evaluate_goodput.py               # 论文 SLO 指标与有效 Goodput 独立核算脚本
│       └── test_v3_adversarial.py            # 11 项对抗回归单测（含内核滑窗、自适应 p 更新与 400 步防饿死验证）
├── policy/                                   # 通用 L2 调度扩展框架与新策略开发目录
└── reports/                                  # 六大场景 × 前 3 张表（126 场 1:1 配对）完整实验报告与建模方案
    ├── JITServe模块消融实验_六场景18表7策略对比报告.md
    └── JITServePolicy_核心算法建模与消融实验完整梳理方案.md
```

## 2. 本地一键运行 `JITServe` 回归单测

```bash
PYTHONPATH=jitserve_ablation python jitserve_ablation/jitserve_ext/test_v3_adversarial.py
```
