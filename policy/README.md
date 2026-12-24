# External Scheduling Policy Testbed (`replays/qwen3.6/policy`)

Unified, non-invasive evaluation platform for external & custom Agentic LLM Serving scheduling policies on `Qwen3.6-35B-A3B + vLLM 0.34.0` (`replay_moe` + `live` tool execution).

## Layout
- `arrivals/<M0..M6>/` — Canonical 20 arrival tables per scenario (`SHA-256` locked 1:1 with `vLLM` baseline).
- `harness/` — Shared fail-fast L2 wrapper (`run_l2_policy_replay_wrapper.py`), single-GPU worker (`run_policy_worker.sh`), multi-GPU lock-safe dispatcher (`dispatch_multi_gpu.py`), and unified auditor/reporter (`evaluate_policies.py`).
- `algorithms/duru/` — High-fidelity implementation of **Duru** (*Towards Fair Resource Sharing in Agentic LLM Serving*, `arXiv:2611.23558`), supporting `duru` (`duru_full`), `duru_router_only`, `duru_sched_only`, and `duru_adm_only`.
- `runs/vllm/<policy_key>/<SCEN>/runs/` — Per-run artifacts including `duru-runtime-proof.json` and `duru-gateway-stats.json`.
- `reports/` — Reproducible Markdown, JSON, and CSV comparison reports.
