"""Layer 2 Gateway local /tokenize service and Qwen3/Qwen3.6 tool & reasoning normalizer."""
from __future__ import annotations

import json
from pathlib import Path
import re
import threading
from typing import Any
from uuid import uuid4

SUPPORTED_ENGINES: tuple[str, ...] = ("vllm", "sglang", "lmdeploy", "trtllm")

_FUNC_BLOCK_RE = re.compile(
    r"<tool_call>\s*<function=([^\s>]+)>\s*(.*?)\s*</function>\s*</tool_call>",
    re.DOTALL,
)
_JSON_TOOL_BLOCK_RE = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
    re.DOTALL,
)
_PARAM_BLOCK_RE = re.compile(
    r"<parameter=([^\s>]+)>\s?(.*?)\s?</parameter>",
    re.DOTALL,
)


def _open_tag_suffix_len(text: str, tag: str = "<tool_call>") -> int:
    """Return length of the longest non-empty proper prefix of ``tag`` at the end of ``text``."""
    max_len = min(len(text), len(tag) - 1)
    for k in range(max_len, 0, -1):
        if tag.startswith(text[-k:]):
            return k
    return 0


def _extract_param_types(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    r"""Build {func_name: {param_name: schema_dict}} from OpenAI tools payload."""
    schema_map: dict[str, dict[str, Any]] = {}
    if not isinstance(tools, list):
        return schema_map
    for item in tools:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if item.get("type") == "function" else item
        if not isinstance(fn, dict):
            continue
        fname = fn.get("name")
        params = fn.get("parameters")
        if isinstance(fname, str) and isinstance(params, dict):
            props = params.get("properties")
            if isinstance(props, dict):
                schema_map[fname] = {
                    str(k): (v if isinstance(v, dict) else {})
                    for k, v in props.items()
                }
    return schema_map


def _coerce_param_value(raw_val: str, prop_schema: dict[str, Any] | None) -> Any:
    """Coerce qwen3_coder XML parameter string according to JSON Schema type."""
    # Trim single leading/trailing newline produced by <parameter=k>\nval\n</parameter>
    val = raw_val
    if val.startswith("\n"):
        val = val[1:]
    if val.endswith("\n"):
        val = val[:-1]

    if not prop_schema:
        return val

    ptype = prop_schema.get("type")
    allowed_types: set[str] = set()
    if isinstance(ptype, str):
        allowed_types.add(ptype)
    elif isinstance(ptype, list):
        allowed_types.update(str(t) for t in ptype)
    for branch_key in ("anyOf", "oneOf"):
        branches = prop_schema.get(branch_key)
        if isinstance(branches, list):
            for br in branches:
                if isinstance(br, dict) and isinstance(br.get("type"), str):
                    allowed_types.add(br["type"])

    if not allowed_types or ("string" in allowed_types and len(allowed_types) == 1):
        return val

    stripped = val.strip()
    if "null" in allowed_types and stripped.lower() in ("null", "none"):
        return None
    if "boolean" in allowed_types:
        if stripped.lower() == "true":
            return True
        if stripped.lower() == "false":
            return False
    if "integer" in allowed_types:
        try:
            return int(stripped)
        except ValueError:
            pass
    if "number" in allowed_types:
        try:
            return float(stripped)
        except ValueError:
            pass
    if "object" in allowed_types or "array" in allowed_types:
        try:
            parsed = json.loads(stripped)
            if ("object" in allowed_types and isinstance(parsed, dict)) or (
                "array" in allowed_types and isinstance(parsed, list)
            ):
                return parsed
        except Exception:
            pass
    if "string" in allowed_types:
        return val
    # Fallback best-effort JSON parse if non-string schema
    try:
        return json.loads(stripped)
    except Exception:
        return val


def split_qwen3_thinking(
    content: str | None,
    existing_reasoning: str | None = None,
    *,
    thinking_enabled: bool = True,
) -> tuple[str | None, str]:
    """Split <think>...</think> or prefix-injected ...</think> from content."""
    if not content:
        return existing_reasoning, content or ""
    if existing_reasoning:
        # Still strip accidental duplicate <think>...</think> wrapper if leaked
        if "</think>" in content:
            after = content.split("</think>", 1)[1].lstrip("\n")
            return existing_reasoning, after
        return existing_reasoning, content

    if "</think>" in content:
        before, after = content.split("</think>", 1)
        if "<think>" in before:
            before = before.split("<think>", 1)[1]
        reasoning = before.strip("\n")
        clean_content = after.lstrip("\n")
        return reasoning, clean_content

    if content.startswith("<think>\n") or content.startswith("<think>"):
        # Unclosed <think> (e.g. truncated at max_tokens)
        reasoning = content.removeprefix("<think>").lstrip("\n")
        return reasoning, ""

    return existing_reasoning, content


def parse_qwen3_coder_tool_calls(
    content: str,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Extract <tool_call><function=...>...</function></tool_call> (or JSON <tool_call>) from text."""
    if "<tool_call>" not in content:
        return content, []

    schema_map = _extract_param_types(tools)
    tool_calls: list[dict[str, Any]] = []

    def _replace_xml_func(match: re.Match[str]) -> str:
        fn_name = match.group(1).strip()
        fn_body = match.group(2)
        fn_props = schema_map.get(fn_name, {})
        args_obj: dict[str, Any] = {}
        for pm in _PARAM_BLOCK_RE.finditer(fn_body):
            p_name = pm.group(1).strip()
            p_raw = pm.group(2)
            args_obj[p_name] = _coerce_param_value(p_raw, fn_props.get(p_name))
        tool_calls.append(
            {
                "id": f"call_{uuid4().hex[:16]}",
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": json.dumps(args_obj, ensure_ascii=False),
                },
            }
        )
        return ""

    cleaned = _FUNC_BLOCK_RE.sub(_replace_xml_func, content)

    if not tool_calls and "<tool_call>" in cleaned:
        def _replace_json_func(match: re.Match[str]) -> str:
            raw_json = match.group(1).strip()
            try:
                obj = json.loads(raw_json)
            except Exception:
                return match.group(0)
            if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
                return match.group(0)
            args = obj.get("arguments", {})
            args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
            tool_calls.append(
                {
                    "id": f"call_{uuid4().hex[:16]}",
                    "type": "function",
                    "function": {"name": obj["name"], "arguments": args_str},
                }
            )
            return ""

        cleaned = _JSON_TOOL_BLOCK_RE.sub(_replace_json_func, cleaned)

    if tool_calls:
        cleaned = cleaned.strip()
    return cleaned, tool_calls


def normalize_non_stream_response(
    resp_obj: dict[str, Any],
    req_payload: dict[str, Any],
    *,
    canonical_id: str | None = None,
) -> dict[str, Any]:
    r"""Normalize id, reasoning_content, and qwen3_coder tool_calls on JSON response."""
    if canonical_id is not None:
        resp_obj["id"] = canonical_id

    choices = resp_obj.get("choices")
    if not isinstance(choices, list) or not choices:
        return resp_obj

    tools = req_payload.get("tools")
    tmpl_kw = req_payload.get("chat_template_kwargs") or {}
    thinking_enabled = bool(tmpl_kw.get("enable_thinking", True))

    for ch in choices:
        if not isinstance(ch, dict):
            continue
        msg = ch.get("message")
        if not isinstance(msg, dict):
            continue
        existing_tc = msg.get("tool_calls")
        existing_rc = msg.get("reasoning_content") or msg.get("reasoning")
        raw_content = msg.get("content")

        if isinstance(raw_content, str) and ("</think>" in raw_content or raw_content.startswith("<think>")):
            rc, cleaned_c = split_qwen3_thinking(
                raw_content,
                existing_rc if isinstance(existing_rc, str) else None,
                thinking_enabled=thinking_enabled,
            )
            if rc is not None and not existing_rc:
                msg["reasoning_content"] = rc
            raw_content = cleaned_c
            msg["content"] = cleaned_c

        if (not existing_tc) and isinstance(raw_content, str) and "<tool_call>" in raw_content:
            cleaned_c, parsed_tc = parse_qwen3_coder_tool_calls(raw_content, tools)
            if parsed_tc:
                msg["content"] = cleaned_c if cleaned_c else None
                msg["tool_calls"] = parsed_tc
                if ch.get("finish_reason") in (None, "stop", ""):
                    ch["finish_reason"] = "tool_calls"

    return resp_obj


class Qwen3StreamNormalizer:
    """Low-latency SSE chunk normalizer for ID rewriting + fallback <think> / <tool_call> parsing."""

    def __init__(
        self,
        req_payload: dict[str, Any],
        *,
        canonical_id: str | None = None,
        enable_parser_fallback: bool = True,
    ) -> None:
        self.tools = req_payload.get("tools")
        self.has_tools = bool(self.tools)
        self.canonical_id = canonical_id
        self.enable_parser_fallback = enable_parser_fallback
        self._native_structured_seen = False
        self._in_tool_block = False
        self._tool_buf = ""
        self._emitted_tool_count = 0
        self._template_model = req_payload.get("model", "")
        self._last_chunk_meta: dict[str, Any] = {}

    def _make_content_chunk(
        self,
        text: str,
        *,
        obj: dict[str, Any] | None = None,
        preserve_delta_role: bool = False,
    ) -> str:
        if obj is not None:
            chunk = json.loads(json.dumps(obj))
            chunk.pop("usage", None)
            new_delta: dict[str, Any] = {"content": text}
            if preserve_delta_role:
                orig_delta = chunk["choices"][0].get("delta") or {}
                if isinstance(orig_delta, dict) and "role" in orig_delta:
                    new_delta["role"] = orig_delta["role"]
            chunk["choices"][0]["delta"] = new_delta
            chunk["choices"][0]["finish_reason"] = None
            return json.dumps(chunk, ensure_ascii=False, separators=(",", ":"))
        tmpl = self._last_chunk_meta
        chunk = {
            "id": tmpl.get("id") or self.canonical_id,
            "object": tmpl.get("object", "chat.completion.chunk"),
            "created": tmpl.get("created", 0),
            "model": tmpl.get("model", self._template_model),
            "choices": [
                {
                    "index": tmpl.get("choice_index", 0),
                    "delta": {"content": text},
                    "finish_reason": None,
                }
            ],
        }
        return json.dumps(chunk, ensure_ascii=False, separators=(",", ":"))

    def _flush_non_tool_buf(self, out_events: list[str], *, obj: dict[str, Any] | None = None) -> None:
        """Flush buffered text that cannot be the start of a `<tool_call>` block."""
        if not self._in_tool_block or not self._tool_buf:
            self._tool_buf = ""
            self._in_tool_block = False
            return
        if "<tool_call>" in self._tool_buf:
            return
        stripped = self._tool_buf.lstrip()
        if self.has_tools:
            suf_len = _open_tag_suffix_len(self._tool_buf)
            if suf_len > 0:
                idx = len(self._tool_buf) - suf_len
                if idx > 0:
                    out_events.append(self._make_content_chunk(self._tool_buf[:idx], obj=obj))
                    self._tool_buf = self._tool_buf[idx:]
                return
        if not "<tool_call>".startswith(stripped) and not stripped.startswith("<tool_call>"):
            flush_txt = self._tool_buf
            self._tool_buf = ""
            self._in_tool_block = False
            out_events.append(self._make_content_chunk(flush_txt, obj=obj))

    def process_sse_data_line(self, data_str: str) -> list[str]:
        """Process one data: <json> payload string and return 0, 1, or more JSON strings to emit."""
        if data_str == "[DONE]":
            out_done: list[str] = []
            if self._tool_buf:
                if self._tool_buf.strip():
                    out_done.append(self._make_content_chunk(self._tool_buf))
                self._tool_buf = ""
                self._in_tool_block = False
            out_done.append("[DONE]")
            return out_done
        try:
            obj = json.loads(data_str)
        except Exception:
            return [data_str]
        if not isinstance(obj, dict):
            return [data_str]

        if self.canonical_id is not None and "id" in obj:
            obj["id"] = self.canonical_id

        if not self.enable_parser_fallback:
            return [json.dumps(obj, ensure_ascii=False, separators=(",", ":"))]

        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices:
            return [json.dumps(obj, ensure_ascii=False, separators=(",", ":"))]

        ch0 = choices[0]
        if not isinstance(ch0, dict):
            return [json.dumps(obj, ensure_ascii=False, separators=(",", ":"))]
        self._last_chunk_meta = {
            "id": obj.get("id") or self.canonical_id,
            "object": obj.get("object", "chat.completion.chunk"),
            "created": obj.get("created", 0),
            "model": obj.get("model", self._template_model),
            "choice_index": ch0.get("index", 0),
        }
        delta = ch0.get("delta") or {}
        if not isinstance(delta, dict):
            return [json.dumps(obj, ensure_ascii=False, separators=(",", ":"))]

        if delta.get("tool_calls") or delta.get("reasoning_content") or delta.get("reasoning"):
            self._native_structured_seen = True

        if self._native_structured_seen:
            out_nat: list[str] = []
            if self._tool_buf:
                if self._tool_buf.strip():
                    out_nat.append(self._make_content_chunk(self._tool_buf, obj=obj))
                self._tool_buf = ""
                self._in_tool_block = False
            out_nat.append(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))
            return out_nat

        c_piece = delta.get("content")
        finish_reason = ch0.get("finish_reason")
        out_events: list[str] = []

        if isinstance(c_piece, str) and c_piece:
            # Handle <tool_call> buffering when upstream engine leaves XML tool tags in delta.content
            combined = self._tool_buf + c_piece if self._in_tool_block else c_piece
            suf_len = _open_tag_suffix_len(combined) if self.has_tools else 0
            if self._in_tool_block or "<tool_call>" in combined or suf_len > 0:
                if not self._in_tool_block and "<tool_call>" in combined:
                    prefix_txt, rest = combined.split("<tool_call>", 1)
                    self._in_tool_block = True
                    self._tool_buf = "<tool_call>" + rest
                    if prefix_txt:
                        out_events.append(
                            self._make_content_chunk(prefix_txt, obj=obj, preserve_delta_role=True)
                        )
                elif not self._in_tool_block:
                    # Partial <tool_call> prefix at chunk boundary: emit preceding text and hold suffix briefly
                    tag_idx = len(combined) - suf_len
                    prefix_txt = combined[:tag_idx]
                    self._in_tool_block = True
                    self._tool_buf = combined[tag_idx:]
                    if prefix_txt:
                        out_events.append(
                            self._make_content_chunk(prefix_txt, obj=obj, preserve_delta_role=True)
                        )
                else:
                    self._tool_buf = combined

                # Emit any complete <tool_call>...</tool_call> blocks immediately (preserving text between them)
                while "</tool_call>" in self._tool_buf:
                    block_end = self._tool_buf.index("</tool_call>") + len("</tool_call>")
                    complete_seg = self._tool_buf[:block_end]
                    self._tool_buf = self._tool_buf[block_end:]
                    cleaned, parsed_tc = parse_qwen3_coder_tool_calls(complete_seg, self.tools)
                    if cleaned:
                        out_events.append(self._make_content_chunk(cleaned, obj=obj))
                    for tc in parsed_tc:
                        tc_chunk = {
                            "id": obj.get("id") or self.canonical_id,
                            "object": obj.get("object", "chat.completion.chunk"),
                            "created": obj.get("created", 0),
                            "model": obj.get("model", self._template_model),
                            "choices": [
                                {
                                    "index": ch0.get("index", 0),
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": self._emitted_tool_count,
                                                "id": tc["id"],
                                                "type": "function",
                                                "function": tc["function"],
                                            }
                                        ]
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        }
                        self._emitted_tool_count += 1
                        out_events.append(json.dumps(tc_chunk, ensure_ascii=False, separators=(",", ":")))
                    if not self._tool_buf.strip():
                        self._tool_buf = ""
                        self._in_tool_block = False

                # Immediately flush buffered text that cannot be a `<tool_call>` prefix (e.g. `<tool_output>`, `TAIL`)
                self._flush_non_tool_buf(out_events, obj=obj)

                if finish_reason is not None:
                    if self._tool_buf:
                        if self._tool_buf.strip():
                            out_events.append(self._make_content_chunk(self._tool_buf, obj=obj))
                        self._tool_buf = ""
                        self._in_tool_block = False
                    if self._emitted_tool_count > 0 and finish_reason in ("stop", ""):
                        finish_reason = "tool_calls"
                    fin_obj = json.loads(json.dumps(obj))
                    fin_obj["choices"][0]["delta"] = {}
                    fin_obj["choices"][0]["finish_reason"] = finish_reason
                    out_events.append(json.dumps(fin_obj, ensure_ascii=False, separators=(",", ":")))
                return out_events

        if finish_reason is not None:
            if self._tool_buf:
                if self._tool_buf.strip():
                    out_events.append(self._make_content_chunk(self._tool_buf, obj=obj))
                self._tool_buf = ""
                self._in_tool_block = False
            if self._emitted_tool_count > 0 and finish_reason == "stop":
                ch0["finish_reason"] = "tool_calls"

        out_events.append(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))
        return out_events


class LocalTokenizerService:
    """Thread-safe local HuggingFace / DeepSeek-V4.1 tokenizer service for Layer 2 Gateway /tokenize."""

    def __init__(self, model_path: Path | None, max_model_len: int = 65536) -> None:
        self.model_path = Path(model_path) if model_path is not None else None
        self.max_model_len = int(max_model_len)
        self._lock = threading.Lock()
        self._tokenizer: Any = None
        self._dsv41_enc_mod: Any = None
        self._load_failed = False
        from bench.model_profile import resolve_model_profile

        self.model_profile = resolve_model_profile(self.model_path)

    @property
    def available(self) -> bool:
        return (
            self.model_path is not None
            and (self.model_path / "tokenizer_config.json").is_file()
            and not self._load_failed
        )

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is not None:
            return self._tokenizer
        with self._lock:
            if self._tokenizer is not None:
                return self._tokenizer
            if self.model_path is None or not (self.model_path / "tokenizer_config.json").is_file():
                self._load_failed = True
                return None
            try:
                from transformers import AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(
                    str(self.model_path),
                    trust_remote_code=True,
                    local_files_only=True,
                )
                if self.model_profile.tokenizer_backend == "deepseek_v41_encoding":
                    enc_py = self.model_path / "encoding" / "encoding.py"
                    if enc_py.is_file():
                        import importlib.util

                        spec = importlib.util.spec_from_file_location("_bench_dsv41_encoding", str(enc_py))
                        if spec is not None and spec.loader is not None:
                            mod = importlib.util.module_from_spec(spec)
                            spec.loader.exec_module(mod)
                            self._dsv41_enc_mod = mod
                return self._tokenizer
            except Exception:
                self._load_failed = True
                return None

    def _render_dsv41_messages(
        self,
        messages: list[dict[str, Any]],
        tools: Any,
        tmpl_kwargs: dict[str, Any],
    ) -> str | None:
        mod = self._dsv41_enc_mod
        if mod is None:
            return None
        conv: list[dict[str, Any]] = []
        for raw_m in messages:
            if not isinstance(raw_m, dict):
                continue
            m = dict(raw_m)
            if m.get("content") is None:
                m["content"] = ""
            conv.append(m)
        if tools and isinstance(tools, list):
            if conv and conv[0].get("role") == "system":
                conv[0] = dict(conv[0])
                conv[0]["tools"] = tools
            else:
                conv.insert(0, {"role": "system", "content": "", "tools": tools})
        thinking = tmpl_kwargs.get("thinking")
        if thinking is None:
            thinking = tmpl_kwargs.get("enable_thinking", True)
        if isinstance(thinking, dict):
            thinking_bool = str(thinking.get("type", "enabled")).lower() != "disabled"
        else:
            thinking_bool = bool(thinking)
        effort = tmpl_kwargs.get("reasoning_effort", self.model_profile.default_reasoning_effort)
        thinking_mode = "thinking" if thinking_bool else "chat"
        prompt = mod.encode_messages(
            conv,
            thinking_mode=thinking_mode,
            drop_thinking=bool(tmpl_kwargs.get("drop_thinking", True)),
            reasoning_effort=effort if thinking_bool else None,
        )
        return prompt if isinstance(prompt, str) else str(prompt[0])

    def tokenize_payload(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        tok = self._get_tokenizer()
        if tok is None:
            return None

        add_special = bool(payload.get("add_special_tokens", True))
        if "prompt" in payload and isinstance(payload["prompt"], str):
            ids = tok.encode(payload["prompt"], add_special_tokens=add_special)
            return {
                "count": len(ids),
                "max_model_len": self.max_model_len,
                "tokens": ids,
            }

        messages = payload.get("messages")
        if isinstance(messages, list):
            add_gen = bool(payload.get("add_generation_prompt", True))
            tools = payload.get("tools")
            tmpl_kwargs = dict(payload.get("chat_template_kwargs") or {})
            if "thinking" in payload and "thinking" not in tmpl_kwargs:
                tmpl_kwargs["thinking"] = payload["thinking"]
            if "reasoning_effort" in payload and "reasoning_effort" not in tmpl_kwargs:
                tmpl_kwargs["reasoning_effort"] = payload["reasoning_effort"]
            if self.model_profile.tokenizer_backend == "deepseek_v41_encoding" and self._dsv41_enc_mod is not None:
                rendered = self._render_dsv41_messages(messages, tools, tmpl_kwargs)
                if rendered is not None:
                    ids = tok.encode(rendered, add_special_tokens=False)
                    return {
                        "count": len(ids),
                        "max_model_len": self.max_model_len,
                        "tokens": ids,
                    }
            res = tok.apply_chat_template(
                messages,
                tools=tools,
                add_generation_prompt=add_gen,
                tokenize=True,
                **tmpl_kwargs,
            )
            if hasattr(res, "input_ids"):
                ids = list(res.input_ids)
            elif isinstance(res, dict) and "input_ids" in res:
                ids = list(res["input_ids"])
            else:
                ids = list(res)
            return {
                "count": len(ids),
                "max_model_len": self.max_model_len,
                "tokens": ids,
            }
        return None
