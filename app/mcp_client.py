"""Streamlit-side MCP client.

Spawns the model server (``python -m salamander.server``) over stdio and keeps one session alive
on a background event loop, so Streamlit's synchronous reruns can call tools
with `bridge.call("find_matches", {...})`.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import threading
import time
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


class MCPError(RuntimeError):
    pass


class MCPBridge:
    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None
        self.server_name = "salamander-matcher"
        self.tools: list[dict] = []
        self.trace: list[dict] = []  # most recent calls, newest last

    def _run(self, coro, timeout: float = 90):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    async def _connect(self) -> None:
        self._stack = AsyncExitStack()
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(SRC), os.environ.get("PYTHONPATH")]))}
        params = StdioServerParameters(command=sys.executable, args=["-m", "salamander.server"], cwd=str(ROOT), env=env)
        read, write = await self._stack.enter_async_context(stdio_client(params))
        self._session = await self._stack.enter_async_context(ClientSession(read, write))
        init = await self._session.initialize()
        self.server_name = init.serverInfo.name
        listed = await self._session.list_tools()
        self.tools = [{"name": t.name, "description": (t.description or "").split("\n")[0]} for t in listed.tools]

    def connect(self) -> "MCPBridge":
        self._run(self._connect())
        return self

    @property
    def connected(self) -> bool:
        return self._session is not None

    async def _call(self, name: str, args: dict) -> Any:
        assert self._session is not None
        res = await self._session.call_tool(name, args)
        if res.isError:
            msg = " ".join(getattr(c, "text", "") for c in res.content) or "tool error"
            msg = re.sub(r"^Error executing tool \w+: ", "", msg)
            raise MCPError(msg)
        if getattr(res, "structuredContent", None):
            sc = res.structuredContent
            return sc.get("result", sc) if set(sc) == {"result"} else sc
        text = "".join(getattr(c, "text", "") for c in res.content)
        return json.loads(text)

    def call(self, name: str, args: dict | None = None) -> Any:
        args = args or {}
        t0 = time.perf_counter()
        try:
            out = self._run(self._call(name, args))
            ok = True
            return out
        except MCPError:
            ok = False
            raise
        except Exception as e:  # transport problem
            ok = False
            raise MCPError(f"MCP call failed: {e}") from e
        finally:
            self.trace.append({"tool": name, "arguments": args, "ms": round((time.perf_counter() - t0) * 1000), "ok": ok})
            del self.trace[:-8]

    def read_resource(self, uri: str) -> str:
        async def _r():
            assert self._session is not None
            r = await self._session.read_resource(uri)
            return "".join(getattr(c, "text", "") for c in r.contents)
        return self._run(_r())
