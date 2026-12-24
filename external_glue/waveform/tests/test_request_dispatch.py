import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from serving_probe import ChatTiming


class RequestDispatchTest(unittest.IsolatedAsyncioTestCase):
    async def exercise(self, gate_size):
        started = []
        scope = {"method": "POST", "path": "/v1/chat/completions"}

        async def app(scope, receive, send):
            started.append(scope["request"])

        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "http.jsonl"
            env = {"AGENT_HTTP_TRACE": str(trace), "AGENT_INITIAL_REQUESTS": str(gate_size)}
            with patch.dict(os.environ, env):
                middleware = ChatTiming(app)
            def call(number):
                return middleware(dict(scope, request=number), None, None)
            first = asyncio.create_task(call(1))
            await asyncio.sleep(0)
            if gate_size:
                self.assertEqual(started, [])
            else:
                self.assertEqual(started, [1])
                self.assertTrue(first.done())
            await asyncio.wait_for(asyncio.gather(first, call(2)), timeout=1)
            await call(3)
            records = sorted(map(json.loads, trace.read_text().splitlines()), key=lambda r: r["order"])
            self.assertFalse(any(r["gate_timeout"] for r in records))
            self.assertEqual([r["gated"] for r in records], [bool(gate_size), bool(gate_size), False])

    async def test_single_arrival_is_forwarded_immediately(self):
        await self.exercise(0)

    async def test_historical_opt_in_only_holds_first_round(self):
        await self.exercise(2)
