#!/usr/bin/env python3
"""
MCP server for RLM (Recursive Language Models) using Claude Code's own quota.

Instead of calling external APIs, this server provides:
1. A Python REPL environment for context manipulation
2. Context chunking and management
3. Session state persistence

Claude Code acts as both the primary agent and sub-agent,
driving the recursive decomposition loop with its own inference quota.
"""

import io
import os
import sys
import traceback
from contextlib import redirect_stdout, redirect_stderr
from typing import Optional

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("fast-rlm")

# Global REPL state — persists across calls within a session
_sessions: dict[str, dict] = {}


def _get_session(session_id: str) -> dict:
    if session_id not in _sessions:
        _sessions[session_id] = {
            "globals": {"__builtins__": __builtins__},
            "history": [],
            "context": None,
            "depth": 0,
            "max_depth": 3,
        }
    return _sessions[session_id]


@mcp.tool()
def rlm_start(
    context: str,
    session_id: str = "default",
    max_depth: int = 3,
    truncate_len: int = 2000,
) -> dict:
    """
    Initialize an RLM session with context for recursive processing.

    Load your long context here. Then use rlm_exec() to write Python code
    that explores, chunks, and processes it — following the RLM pattern.

    Args:
        context: The full text/data to process (can be very long).
        session_id: Session identifier (default "default").
        max_depth: Maximum recursion depth for sub-agent calls.
        truncate_len: Max chars to show in print() output.

    Returns:
        Session info with context stats.
    """
    session = _get_session(session_id)
    session["context"] = context
    session["max_depth"] = max_depth
    session["truncate_len"] = truncate_len
    session["globals"]["context"] = context
    session["depth"] = 0
    session["history"] = []

    return {
        "session_id": session_id,
        "context_length": len(context),
        "context_lines": context.count("\n") + 1,
        "context_preview": context[:500] + ("..." if len(context) > 500 else ""),
        "max_depth": max_depth,
        "instructions": (
            "Session ready. Use rlm_exec() to run Python code in the REPL. "
            "The `context` variable holds your full input. "
            "Use rlm_chunk() to split context into manageable pieces. "
            "Process each chunk yourself (you ARE the LLM), then aggregate. "
            "Call rlm_finish() when done."
        ),
    }


@mcp.tool()
def rlm_exec(
    code: str,
    session_id: str = "default",
) -> dict:
    """
    Execute Python code in the RLM REPL environment.

    The REPL persists state between calls (like a Jupyter notebook).
    The `context` variable is pre-loaded with your input data.

    Use print() to inspect intermediate results.
    Use standard Python to slice, regex, chunk, and transform the context.

    Args:
        code: Python code to execute in the REPL.
        session_id: Session identifier.

    Returns:
        Dict with stdout output, any errors, and variable names in scope.
    """
    session = _get_session(session_id)
    truncate_len = session.get("truncate_len", 2000)

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()

    try:
        with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            exec(code, session["globals"])
    except Exception:
        stderr_buf.write(traceback.format_exc())

    stdout = stdout_buf.getvalue()
    stderr = stderr_buf.getvalue()

    # Truncate output to avoid blowing up context
    if len(stdout) > truncate_len:
        stdout = stdout[:truncate_len] + f"\n... [truncated, {len(stdout_buf.getvalue())} total chars]"
    if len(stderr) > truncate_len:
        stderr = stderr[:truncate_len] + f"\n... [truncated]"

    session["history"].append({"code": code, "stdout": stdout[:200], "error": bool(stderr)})

    # List user-defined variables (skip builtins and modules)
    user_vars = [
        k for k, v in session["globals"].items()
        if not k.startswith("_") and k != "context" and not callable(v) and not isinstance(v, type(sys))
    ]

    result = {"stdout": stdout, "variables": user_vars[:30]}
    if stderr:
        result["stderr"] = stderr
    return result


@mcp.tool()
def rlm_chunk(
    chunk_size: int = 100000,
    overlap: int = 500,
    session_id: str = "default",
    separator: Optional[str] = None,
) -> dict:
    """
    Split the session context into chunks for recursive processing.

    Creates a `chunks` variable in the REPL with the split pieces.

    Args:
        chunk_size: Target characters per chunk (default 100K).
        overlap: Character overlap between chunks (default 500).
        session_id: Session identifier.
        separator: Optional separator to split on (e.g. "\\n## " for markdown headers).
                   If None, splits by character count.

    Returns:
        Number of chunks created and their sizes.
    """
    session = _get_session(session_id)
    ctx = session["globals"].get("context", "")
    if not ctx:
        return {"error": "No context loaded. Call rlm_start() first."}

    if separator:
        raw_chunks = ctx.split(separator)
        # Re-add separator to each chunk (except first)
        chunks = [raw_chunks[0]] + [separator + c for c in raw_chunks[1:]]
        # Merge small chunks
        merged = []
        current = ""
        for c in chunks:
            if len(current) + len(c) <= chunk_size:
                current += c
            else:
                if current:
                    merged.append(current)
                current = c
        if current:
            merged.append(current)
        chunks = merged
    else:
        chunks = []
        start = 0
        while start < len(ctx):
            end = min(start + chunk_size, len(ctx))
            chunks.append(ctx[start:end])
            start = end - overlap if end < len(ctx) else end

    session["globals"]["chunks"] = chunks

    return {
        "num_chunks": len(chunks),
        "chunk_sizes": [len(c) for c in chunks],
        "total_chars": len(ctx),
        "variable": "chunks",
        "instructions": (
            f"Created {len(chunks)} chunks in `chunks` variable. "
            "Now process each chunk: read chunks[i], analyze it, store results. "
            "You (Claude) are the LLM — no external API needed. "
            "After processing all chunks, aggregate results and call rlm_finish()."
        ),
    }


@mcp.tool()
def rlm_read_chunk(
    index: int,
    session_id: str = "default",
    max_chars: int = 50000,
) -> dict:
    """
    Read a specific chunk from the session.

    Args:
        index: Chunk index (0-based).
        session_id: Session identifier.
        max_chars: Maximum characters to return (default 50K).

    Returns:
        The chunk content and metadata.
    """
    session = _get_session(session_id)
    chunks = session["globals"].get("chunks", [])
    if not chunks:
        return {"error": "No chunks. Call rlm_chunk() first."}
    if index < 0 or index >= len(chunks):
        return {"error": f"Index {index} out of range [0, {len(chunks)-1}]"}

    chunk = chunks[index]
    truncated = len(chunk) > max_chars

    return {
        "index": index,
        "total_chunks": len(chunks),
        "chunk_length": len(chunk),
        "truncated": truncated,
        "content": chunk[:max_chars] + ("..." if truncated else ""),
    }


@mcp.tool()
def rlm_store(
    key: str,
    value: str,
    session_id: str = "default",
) -> dict:
    """
    Store a result/finding from processing a chunk.

    Use this to accumulate results as you process each chunk.
    Results are stored in a `results` dict in the REPL.

    Args:
        key: Label for this result (e.g. "chunk_0_summary", "finding_3").
        value: The result text to store.
        session_id: Session identifier.

    Returns:
        Current keys in the results buffer.
    """
    session = _get_session(session_id)
    if "results" not in session["globals"]:
        session["globals"]["results"] = {}
    session["globals"]["results"][key] = value

    return {
        "stored": key,
        "total_results": len(session["globals"]["results"]),
        "all_keys": list(session["globals"]["results"].keys()),
    }


@mcp.tool()
def rlm_finish(
    session_id: str = "default",
) -> dict:
    """
    Finalize the RLM session and return all accumulated results.

    Args:
        session_id: Session identifier.

    Returns:
        All stored results, session stats, and history.
    """
    session = _get_session(session_id)
    results = session["globals"].get("results", {})

    summary = {
        "results": results,
        "stats": {
            "context_length": len(session["globals"].get("context", "")),
            "num_chunks": len(session["globals"].get("chunks", [])),
            "num_results": len(results),
            "repl_steps": len(session["history"]),
        },
    }

    # Clean up session
    if session_id in _sessions:
        del _sessions[session_id]

    return summary


@mcp.tool()
def rlm_system_prompt() -> str:
    """
    Returns the RLM system prompt for Claude Code to use when
    processing long contexts recursively.

    Use this prompt as instructions for how to drive the RLM loop.
    """
    return """You are operating as a Recursive Language Model (RLM).

WORKFLOW:
1. Call rlm_start(context=<long text>, max_depth=3) to load context
2. Call rlm_chunk() to split into manageable pieces
3. For each chunk, call rlm_read_chunk(index=i) to read it
4. Analyze each chunk yourself and store findings with rlm_store(key, value)
5. After all chunks, aggregate your findings into a final answer
6. Call rlm_finish() to return everything

PRINCIPLES:
- You ARE the LLM — no external API calls needed, uses your own quota
- Process chunks in parallel where possible (read multiple, analyze, store)
- Build up findings incrementally in the results buffer
- Use rlm_exec() for any Python manipulation (regex, parsing, counting)
- Keep intermediate results concise to preserve your context window
- Recursion: if a chunk is still too large, re-chunk it with rlm_chunk()

This uses zero external API cost — all inference is your own."""


if __name__ == "__main__":
    mcp.run()