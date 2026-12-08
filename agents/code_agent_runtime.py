"""Shared runtime for the General and House Code Agents.

Both agents give a model the same job: write a tiny Python program over an
approved function table. The parts that must behave identically live here — the
AST allow-list, positional-argument normalisation, sandboxed execution,
history/evidence formatting, and the shape of the local-model clients. Prompts,
tool tables and per-agent limits stay in ``general_agent.py`` and
``house_agent.py``.
"""

from __future__ import annotations

import ast
import inspect
import re
from typing import Any

from langchain_core.messages import ToolMessage
from langchain_openai import ChatOpenAI

from config import LLM_STOP_SEQUENCES, settings
from services.guardrails import OutlinesStructuredClient


def build_chat_model(max_tokens: int) -> ChatOpenAI:
    """A deterministic client for one agent role; the roles differ only in their token cap."""
    return ChatOpenAI(
        base_url=settings.llama_server_base_url,
        api_key="not-needed",
        model=settings.llama_server_model,
        temperature=0.0,
        max_tokens=min(getattr(settings, "agent_max_tokens", 2000), max_tokens),
        timeout=settings.llm_request_timeout,
        max_retries=settings.llm_max_retries,
        stop=LLM_STOP_SEQUENCES,
    )


def build_structured_client(output_schema: Any, *, max_tokens: int = 256) -> OutlinesStructuredClient:
    """Grammar-constrained client used for the Approved Action IR fallback."""
    return OutlinesStructuredClient(
        base_url=settings.llama_server_base_url,
        api_key="not-needed",
        model=settings.llama_server_model,
        output_schema=output_schema,
        temperature=0.0,
        max_tokens=max_tokens,
        timeout=settings.llm_request_timeout,
        max_retries=settings.llm_max_retries,
        stop=LLM_STOP_SEQUENCES,
    )


def extract_text(resp: Any) -> str:
    content = getattr(resp, "content", resp)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "".join(parts).strip()
    return str(content).strip()


def clean_code(raw: str) -> str:
    text = (raw or "").strip()
    text = re.sub(r"^```(?:python)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _bounded_history(history: list[dict] | None, max_chars: int) -> list[dict]:
    items = list(history or [])
    kept: list[dict] = []
    total = 0
    for item in reversed(items):
        content = str(item.get("content") or "")
        if kept and total + len(content) > max_chars:
            break
        kept.append({"role": item.get("role", "user"), "content": content})
        total += len(content)
    kept.reverse()
    return kept


def messages_to_text(history: list[dict] | None, current_message: str, *, max_chars: int = 12000) -> str:
    """Render the recent conversation plus the current request for a prompt."""
    lines = []
    for item in _bounded_history(history, max_chars):
        role = item.get("role", "user").upper()
        lines.append(f"{role}: {item.get('content', '')}")
    lines.append(f"USER: {current_message}")
    return "\n\n".join(lines)


def render_evidence(calls: list[tuple[str, Any]], *, max_chars: int) -> str:
    chunks = []
    for name, result in calls:
        text = str(result)
        if len(text) > max_chars:
            text = text[:max_chars] + "\n...[truncated]"
        chunks.append(f"[{name}]\n{text}")
    return "\n\n".join(chunks)


def tool_messages_from_calls(calls: list[tuple[str, Any]], *, id_prefix: str) -> list[ToolMessage]:
    return [
        ToolMessage(content=str(result), tool_call_id=f"{id_prefix}-{i}", name=name)
        for i, (name, result) in enumerate(calls)
    ]


def invoke_approved(name: str, function_obj, args: tuple, kwargs: dict, *, error_class):
    """Invoke an approved application function robustly.

    The agents ask for keyword arguments, but local models occasionally emit
    positional ones. Because the callable set is already allow-listed it is safe
    to map them onto the declared parameters instead of failing the entire turn.
    """
    if args:
        if hasattr(function_obj, "args_schema"):
            fields = list(getattr(function_obj.args_schema, "model_fields", {}).keys())
        elif hasattr(function_obj, "func"):
            fields = list(inspect.signature(function_obj.func).parameters.keys())
        else:
            fields = list(inspect.signature(function_obj).parameters.keys())

        if len(args) > len(fields):
            raise error_class(f"Too many positional arguments for approved function '{name}'.")
        for field, value in zip(fields, args):
            if field in kwargs:
                raise error_class(f"Argument '{field}' was supplied both positionally and by keyword.")
            kwargs[field] = value

    if hasattr(function_obj, "invoke"):
        return function_obj.invoke(kwargs)
    return function_obj(**kwargs)


def validate_program(
    source: str,
    approved_names: set[str],
    *,
    error_class,
    max_chars: int,
    function_label: str = "application",
    allow_positional: bool = False,
) -> ast.Module:
    """Validate generated code as a tiny safe DSL over approved functions."""
    if not source:
        raise error_class("Code agent returned empty code.")
    if len(source) > max_chars:
        raise error_class("Generated code exceeded the maximum size.")

    from services.guardrails import CodeAgentGuardrail

    guard_res = CodeAgentGuardrail.validate_code_program(source, approved_names, max_chars=max_chars)
    if not guard_res.passed:
        raise error_class("; ".join(guard_res.reasons))

    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        raise error_class(f"Generated code is invalid Python: {exc}") from exc

    allowed_stmt = (ast.Assign, ast.Expr)

    assigned_names: set[str] = set()
    call_count = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.stmt) and not isinstance(node, allowed_stmt):
            raise error_class(
                f"Unsupported statement {type(node).__name__}; only assignments and function calls are allowed."
            )

        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Attribute, ast.Subscript, ast.Lambda)):
            raise error_class(f"Unsupported expression {type(node).__name__}.")

        if isinstance(node, ast.Assign):
            if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                raise error_class("Assignments must target one simple variable name.")
            assigned_names.add(node.targets[0].id)

        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in assigned_names and node.id not in approved_names:
                raise error_class(f"Unknown variable '{node.id}' in generated code.")

        if isinstance(node, ast.Call):
            call_count += 1
            if not isinstance(node.func, ast.Name) or node.func.id not in approved_names:
                raise error_class(f"Generated code may call only approved {function_label} functions.")
            if node.args and not allow_positional:
                raise error_class(f"Use keyword arguments for {function_label} functions.")
            for kw in node.keywords:
                if kw.arg is None:
                    raise error_class("**kwargs are not allowed.")

        if isinstance(node, ast.Expr) and not isinstance(node.value, ast.Call):
            raise error_class("Only bare function-call expressions are allowed.")

        if isinstance(node, (ast.If, ast.For, ast.While, ast.Try, ast.With, ast.FunctionDef, ast.ClassDef)):
            raise error_class("Control flow and definitions are not allowed in generated code.")

    if call_count == 0:
        raise error_class(f"Generated code must call at least one approved {function_label} function.")
    return tree


def execute_program(
    source: str,
    approved_functions: dict,
    *,
    error_class,
    max_chars: int,
    filename: str,
    function_label: str = "application",
    allow_positional: bool = False,
) -> tuple[Any, list[tuple[str, Any]]]:
    """Validate and execute the generated program; return ``(final_result, calls)``."""
    tree = validate_program(
        source,
        set(approved_functions),
        error_class=error_class,
        max_chars=max_chars,
        function_label=function_label,
        allow_positional=allow_positional,
    )
    calls: list[tuple[str, Any]] = []

    namespace: dict[str, Any] = {}
    for name, fn in approved_functions.items():

        def make_wrapper(function_name: str, function_obj):
            def wrapped(*args, **kwargs):
                result = invoke_approved(function_name, function_obj, args, kwargs, error_class=error_class)
                calls.append((function_name, result))
                return result

            return wrapped

        namespace[name] = make_wrapper(name, fn)

    namespace["__builtins__"] = {}
    exec(compile(tree, filename, "exec"), namespace, namespace)

    final_result = namespace.get("final_result")
    if final_result is None and calls:
        final_result = calls[-1][1]
    if final_result is None:
        raise error_class("Generated code did not produce a result.")
    return final_result, calls
