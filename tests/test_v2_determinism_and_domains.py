"""Unit tests for v2 6-family zero-sanitization determinism, Tau 4 domains, HotpotQA X-Branch-Idx, and 4 gap fixes."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

from bench.contracts import get_active_model_id
from bench.plugins.bfcl_plugin import BFCLPlugin
from bench.plugins.tau_plugin import parse_tau_case_id, _TAU_ONLINE_RUNNER, _TAU_OFFLINE_GRADE
from bench.replay.gateway_router import (
    GatewayReplayRouter,
    canonicalize_messages_for_hash,
    compute_messages_sha256,
)
from bench.replay.roster_646 import task_slug


class V2DeterminismAndDomainsTests(unittest.TestCase):
    def test_tau_4_domain_parsing_and_slug(self) -> None:
        self.assertEqual(parse_tau_case_id("25"), ("retail", "25"))
        self.assertEqual(parse_tau_case_id("retail/0"), ("retail", "0"))
        self.assertEqual(parse_tau_case_id("airline/12"), ("airline", "12"))
        self.assertEqual(parse_tau_case_id("banking_knowledge/task_001"), ("banking_knowledge", "task_001"))
        tele_id = "telecom/[mms_issue]airplane_mode_on|data_mode_off[PERSONA:Hard]"
        self.assertEqual(
            parse_tau_case_id(tele_id),
            ("telecom", "[mms_issue]airplane_mode_on|data_mode_off[PERSONA:Hard]"),
        )
        with self.assertRaises(ValueError):
            parse_tau_case_id("unknown_domain/1")

        self.assertEqual(task_slug("tau", "retail/0"), "tau__retail__0")
        self.assertEqual(task_slug("tau", "airline/0"), "tau__airline__0")
        self.assertEqual(task_slug("tau", "banking_knowledge/task_001"), "tau__banking_knowledge__task_001")
        self.assertEqual(task_slug("tau", "25"), "tau__25")
        long_tele = "telecom/" + ("x" * 260)
        long_slug = task_slug("tau", long_tele)
        self.assertLessEqual(len(long_slug), 200)
        self.assertIn("__h", long_slug)

    def test_tau_online_runner_contains_offline_determinism_hooks(self) -> None:
        self.assertIn("--retrieval-config", _TAU_ONLINE_RUNNER)
        self.assertIn("grep_only", _TAU_ONLINE_RUNNER)
        self.assertIn("GrepRetriever", _TAU_ONLINE_RUNNER)
        self.assertIn("Random(20261209)", _TAU_ONLINE_RUNNER)
        self.assertIn("deferred_nl_assertions", _TAU_OFFLINE_GRADE)
        self.assertIn("RewardType.NL_ASSERTION", _TAU_OFFLINE_GRADE)

    def test_gateway_router_branch_idx_disambiguation(self) -> None:
        msgs = [
            {"role": "system", "content": "Solve HotpotQA."},
            {"role": "user", "content": "Question: Who directed Inception?"},
        ]
        mhash = compute_messages_sha256(msgs)
        router = GatewayReplayRouter(
            {
                "tasks": {
                    "t1": {
                        "turns": [
                            {
                                "idx": 0,
                                "turn_idx": 1,
                                "x_request_id": "t1__b0",
                                "canonical_rid": "chatcmpl-t1__b0",
                                "x_branch_idx": "iter1_exp_0",
                                "role": "agent",
                                "temperature": 0.15,
                                "messages_sha256": mhash,
                                "system_sha256": "s1",
                            },
                            {
                                "idx": 1,
                                "turn_idx": 2,
                                "x_request_id": "t1__b1",
                                "canonical_rid": "chatcmpl-t1__b1",
                                "x_branch_idx": "iter1_exp_1",
                                "role": "agent",
                                "temperature": 0.7,
                                "messages_sha256": mhash,
                                "system_sha256": "s1",
                            },
                            {
                                "idx": 2,
                                "turn_idx": 3,
                                "x_request_id": "t1__b2",
                                "canonical_rid": "chatcmpl-t1__b2",
                                "x_branch_idx": "iter1_exp_2",
                                "role": "agent",
                                "temperature": 0.7,
                                "messages_sha256": mhash,
                                "system_sha256": "s1",
                            },
                        ]
                    }
                }
            }
        )
        m2 = router.resolve_turn("t1", "agent", {"messages": msgs, "temperature": 0.7}, branch_idx="iter1_exp_2")
        m1 = router.resolve_turn("t1", "agent", {"messages": msgs, "temperature": 0.7}, branch_idx="iter1_exp_1")
        m0 = router.resolve_turn("t1", "agent", {"messages": msgs, "temperature": 0.15}, branch_idx="iter1_exp_0")
        self.assertEqual(m2["x_request_id"], "t1__b2")
        self.assertEqual(m1["x_request_id"], "t1__b1")
        self.assertEqual(m0["x_request_id"], "t1__b0")

    def test_canonicalize_strips_optional_none_fields(self) -> None:
        vllm_style = [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "calling",
                "refusal": None,
                "audio": None,
                "function_call": None,
                "annotations": None,
                "reasoning": None,
                "tool_calls": [{"id": "tc-1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
            },
        ]
        sglang_style = [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "calling",
                "reasoning": None,
                "tool_calls": [{"id": "tc-2", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
            },
        ]
        self.assertEqual(canonicalize_messages_for_hash(vllm_style), canonicalize_messages_for_hash(sglang_style))
        self.assertEqual(compute_messages_sha256(vllm_style), compute_messages_sha256(sglang_style))

    def test_gap_fix_bfcl_hotpot_sab_swe(self) -> None:
        # Gap #4: BFCL PYTHONHASHSEED=0
        with tempfile.TemporaryDirectory() as td:
            env = BFCLPlugin()._build_env(Path(td))
            self.assertEqual(env.get("PYTHONHASHSEED"), "0")

        # Gap #2: HotpotQA SQLite ORDER BY deterministic doc_id tie-breaker
        ret_src = Path("external_glue/hotpotqa/offline_wiki/offline_wiki_retriever.py").read_text(encoding="utf-8")
        self.assertEqual(ret_src.count("ORDER BY rank_score ASC, p.doc_id ASC"), 2)

        # Gap #3: SAB SOURCE_DATE_EPOCH=0 & pure PRNG seeding (ZERO RDLogger suppression!)
        sab_src = Path("external_glue/sab/rootless_sab_python.py").read_text(encoding="utf-8")
        self.assertIn('"PYTHONHASHSEED": "0"', sab_src)
        self.assertIn('"SOURCE_DATE_EPOCH": "0"', sab_src)
        self.assertIn("MPLCONFIGDIR", sab_src)
        self.assertIn("_det_random.seed(0)", sab_src)
        self.assertNotIn("RDLogger", sab_src)

        # Gap #1a & #1b: SWE L2a+ + tempfile sitecustomize PRNG seed + prepare() __pycache__ cleanup
        swe_exec = Path("external_glue/swe/swe_chroot_exec.py").read_text(encoding="utf-8")
        self.assertIn("ADDR_NO_RANDOMIZE", swe_exec)
        self.assertIn("sched_setaffinity", swe_exec)
        self.assertIn('"PYTHONHASHSEED": "0"', swe_exec)
        self.assertIn('"OMP_NUM_THREADS": "1"', swe_exec)
        self.assertIn("_det_tempfile_rng", swe_exec)
        self.assertIn('env["PYTHONPATH"] = "/etc/swe_det_hook"', swe_exec)

        swe_plug = Path("bench/plugins/swe_plugin.py").read_text(encoding="utf-8")
        self.assertIn("find /testbed -name __pycache__", swe_plug)
        self.assertIn("SWE_EXPANDED_ASSETS_ROOT", swe_plug)

    def test_swe_tempfile_sitecustomize_produces_identical_names_across_subprocesses(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hook_dir = Path(td) / "swe_det_hook"
            hook_dir.mkdir()
            (hook_dir / "sitecustomize.py").write_text(
                "import os as _os, random as _random, tempfile as _tempfile\n"
                "def _det(self):\n"
                "    p = _os.getpid()\n"
                "    if p != getattr(self, '_rng_pid', None):\n"
                "        self._rng = _random.Random(0)\n"
                "        self._rng_pid = p\n"
                "    return self._rng\n"
                "_tempfile._RandomNameSequence.rng = property(_det)\n",
                encoding="utf-8",
            )
            env = {**os.environ, "PYTHONPATH": str(hook_dir)}
            cmd = [sys.executable, "-c", "import tempfile; s = tempfile._get_candidate_names(); print([next(s) for _ in range(4)])"]
            r1 = subprocess.check_output(cmd, env=env, text=True).strip()
            r2 = subprocess.check_output(cmd, env=env, text=True).strip()
            self.assertEqual(r1, r2)
            self.assertEqual(len(eval(r1)), 4)
            self.assertEqual(len(set(eval(r1))), 4)

    def test_tac_deterministic_rc_ids_and_zip_artifacts(self) -> None:
        wb_dir = str(Path("external_glue/tac/worker_bundle").resolve())
        saved_mods = {
            k: sys.modules.pop(k)
            for k in ("runtime", "file_tools", "service_tools", "rocket_tools", "det_artifact")
            if k in sys.modules
        }
        saved_sys_path = list(sys.path)
        sys.path[:] = [wb_dir] + [x for x in sys.path if x != wb_dir]
        try:
            import det_artifact
            import rocket_tools

            calls = []
            ep = {"port": 3000, "token": "t", "user_id": "u1"}
            rt = rocket_tools.RocketTools(ep, [])

            def _fake_api(method, path, params=None, data=None, **kw):
                calls.append((method, path, data))
                if path == "/im.create":
                    return {"room": {"rid": "dm_room_1"}}
                if path == "/users.info":
                    return {"user": {"_id": "u2", "username": "bob"}}
                if path == "/chat.sendMessage":
                    msg = dict(data["message"])
                    msg["u"] = {"_id": "u1"}
                    return {"message": msg}
                raise AssertionError(path)

            rt.api_request = _fake_api
            m1 = rt.post_message("chan1", "hello")
            m2 = rt.rc_send_direct_message("bob", "hi bob")
            self.assertEqual(calls[0][1], "/chat.sendMessage")
            self.assertTrue(m1["_id"].startswith("tacm"))
            self.assertTrue(m2["_id"].startswith("tacm"))
            self.assertNotEqual(m1["_id"], m2["_id"])

            rt2 = rocket_tools.RocketTools(ep, [])
            rt2.api_request = _fake_api
            self.assertEqual(rt2.post_message("chan1", "hello")["_id"], m1["_id"])
            self.assertEqual(rt2.rc_send_direct_message("bob", "hi bob")["_id"], m2["_id"])

            svc_src = Path("external_glue/tac/worker_bundle/service_tools.py").read_text(encoding="utf-8")
            self.assertIn("/chat.sendMessage", svc_src)
            self.assertNotIn("/chat.postMessage", svc_src)

            sample_xml = b'<cp:coreProperties><dcterms:modified xsi:type="dcterms:W3CDTF">2026-12-09T12:12:47Z</dcterms:modified></cp:coreProperties>'
            norm_xml = det_artifact._normalize_xml_member_dates("docProps/core.xml", sample_xml)
            self.assertIn(b"2025-01-01T00:00:00Z", norm_xml)
            self.assertNotIn(b"2026-12-09", norm_xml)

            with tempfile.TemporaryDirectory() as td:
                p1 = Path(td) / "a.docx"
                p2 = Path(td) / "b.docx"
                for p in (p1, p2):
                    with ZipFile(p, "w") as zf:
                        det_artifact.write_zip_str_deterministic(zf, "word/document.xml", "<w/>")
                self.assertEqual(p1.read_bytes(), p2.read_bytes())
        finally:
            for k in ("runtime", "file_tools", "service_tools", "rocket_tools", "det_artifact"):
                sys.modules.pop(k, None)
            sys.modules.update(saved_mods)
            sys.path[:] = saved_sys_path

    def test_get_active_model_id_env_override(self) -> None:
        old = os.environ.get("BENCH_MODEL_ID")
        try:
            os.environ["BENCH_MODEL_ID"] = "Test-Model-X"
            self.assertEqual(get_active_model_id(), "Test-Model-X")
        finally:
            if old is None:
                os.environ.pop("BENCH_MODEL_ID", None)
            else:
                os.environ["BENCH_MODEL_ID"] = old


    def test_gate_v2_k3_determinism_import_and_token_counting(self) -> None:
        import importlib.util

        gate_path = Path(__file__).resolve().parents[1] / "scripts/gate_v2_k3_determinism.py"
        spec = importlib.util.spec_from_file_location("gate_v2_k3_determinism", gate_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Verify JSON-string tool_calls arguments are normalized into dicts for Jinja chat templates
        msgs = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "foo", "arguments": '{"x": 1}'}}
                ],
            }
        ]
        norm = mod._normalize_msgs_for_jinja(msgs)
        self.assertEqual(norm[0]["tool_calls"][0]["function"]["arguments"], {"x": 1})

        class _DummyListTok:
            def apply_chat_template(self, messages, **kwargs):
                self.last_kwargs = kwargs
                return [101, 102, 103, 104, 105]

        tok_list = _DummyListTok()
        cnt = mod.count_prompt_tokens(tok_list, {"messages": msgs, "tools": [{"type": "function"}]})
        self.assertEqual(cnt, 5)
        self.assertTrue(tok_list.last_kwargs["tokenize"])

        class _DummyBatchEncoding:
            def __init__(self, ids):
                self.input_ids = ids

        class _DummyBETok:
            def apply_chat_template(self, messages, **kwargs):
                self.last_kwargs = kwargs
                return _DummyBatchEncoding([1, 2, 3, 4, 5, 6])

        tok_be = _DummyBETok()
        self.assertEqual(mod.count_prompt_tokens(tok_be, {"messages": msgs}), 6)
        self.assertTrue(tok_be.last_kwargs["tokenize"])

    def test_swe_git_date_and_matplotlib_cache_hardening(self) -> None:
        root = Path(__file__).resolve().parents[1]
        chroot_src = (root / "external_glue/swe/swe_chroot_exec.py").read_text(encoding="utf-8")
        for key in (
            "GIT_AUTHOR_DATE",
            "GIT_COMMITTER_DATE",
            "GIT_AUTHOR_NAME",
            "GIT_AUTHOR_EMAIL",
            "GIT_COMMITTER_NAME",
            "GIT_COMMITTER_EMAIL",
        ):
            self.assertIn(key, chroot_src)
        swe_src = (root / "bench/plugins/swe_plugin.py").read_text(encoding="utf-8")
        self.assertIn("import matplotlib.font_manager as fm", swe_src)

    def test_tau_offline_grade_script_and_domain_hooks(self) -> None:
        from bench.plugins.tau_plugin import _TAU_OFFLINE_GRADE, TauPlugin

        # Verify all 3 historical c73d8645 bugs + retail_nl40 + telecom proxy + grade.log tail are fixed
        self.assertIn("import os\n", _TAU_OFFLINE_GRADE)
        self.assertIn('DOMAIN = str(CONFIG.get("domain") or os.environ.get("TAU_DOMAIN") or "").strip()', _TAU_OFFLINE_GRADE)
        self.assertIn('eval_env_kwargs["retrieval_variant"] = "grep_only"', _TAU_OFFLINE_GRADE)
        self.assertIn("GrepRetriever.retrieve = _det_retrieve", _TAU_OFFLINE_GRADE)
        self.assertIn("_build_eval_env_kwargs(results, task, sim, loaded_language=loaded_language)", _TAU_OFFLINE_GRADE)
        self.assertNotIn("_build_eval_env_kwargs(results, eval_task,", _TAU_OFFLINE_GRADE)
        self.assertIn("_TelecomUuidProxy", _TAU_OFFLINE_GRADE)

        tau_src = (Path(__file__).resolve().parents[1] / "bench/plugins/tau_plugin.py").read_text(encoding="utf-8")
        self.assertIn('"TAU_DOMAIN": _domain', tau_src)
        self.assertIn('"grade_log_tail": tail', tau_src)

if __name__ == "__main__":
    unittest.main()
