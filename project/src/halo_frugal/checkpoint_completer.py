"""Load one instruct checkpoint and turn its text into search_docs and open_page calls."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from halo_frugal.eval_agent import TOOL_NAMES, ModelTurn, ToolCall, parse_tool_text

MAX_NEW_TOKENS = 512
TOOLS = (
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search the local documentation index.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "k": {"type": "integer", "minimum": 1, "maximum": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_page",
            "description": "Read a passage of a saved page. Omit offset for the passage closest to the question.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}, "offset": {"type": "integer", "minimum": 0}},
                "required": ["url"],
            },
        },
    },
)
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_TOOL_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_MISTRAL_ARGS_CALL = re.compile(r"\[TOOL_CALLS\]\s*([A-Za-z0-9_]+)\s*\[ARGS\]\s*(\{.*?\})(?=\s*(?:\[TOOL_CALLS\]|$))", re.DOTALL)


def adapter_base_id(checkpoint: str) -> str | None:
    """Base Hub id when `checkpoint` is a PEFT adapter directory."""
    config_path = Path(checkpoint) / "adapter_config.json"
    if not config_path.is_file():
        return None
    data = json.loads(config_path.read_text(encoding="utf-8"))
    base = data.get("base_model_name_or_path")
    if isinstance(base, str) and base.strip():
        return base.strip()
    return None


def resolve_template_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Turn a bare tool result into a user message the instruct template accepts."""
    resolved = []
    for message in messages:
        if message.get("role") != "tool":
            resolved.append({"role": message["role"], "content": message.get("content") or ""})
            continue
        resolved.append({"role": "user", "content": "Tool result:\n" + (message.get("content") or "")})
    return resolved


def _json_objects(text: str) -> list[str]:
    found: list[str] = []
    start: int | None = None
    depth = 0
    in_string = False
    escape = False
    for index, char in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
            continue
        if char == "{":
            if depth == 0:
                start = index
            depth += 1
            continue
        if char == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                found.append(text[start : index + 1])
                start = None
    return found


def _call_from_json(blob: str) -> ToolCall | None:
    try:
        payload = json.loads(blob)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    arguments = payload.get("arguments", payload.get("args"))
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = None
        payload = {**payload, "arguments": arguments}
    name = str(payload.get("tool") or payload.get("name") or "")
    if name not in TOOL_NAMES and "tool" not in payload and "name" not in payload:
        return None
    encoded = json.dumps(payload)
    return parse_tool_text(encoded)


def parse_generation(text: str) -> tuple[str, list[ToolCall]]:
    """Split one generation into an answer and tool calls. A think block is dropped."""
    visible = _THINK_BLOCK.sub("", text).strip()
    blocks = _TOOL_BLOCK.findall(visible)
    if blocks:
        calls: list[ToolCall] = []
        for block in blocks:
            parsed = _call_from_json(block.strip())
            if parsed is None:
                parsed = ToolCall(name="", arguments={}, parsed=False, raw=block)
            calls.append(parsed)
        answer = _TOOL_BLOCK.sub("", visible).strip()
        return answer, calls
    # Native Ministral-3 / Mistral v7 syntax: [TOOL_CALLS]name[ARGS]{...}
    mistral_matches = list(_MISTRAL_ARGS_CALL.finditer(visible))
    if mistral_matches:
        calls = []
        for m in mistral_matches:
            name, args_blob = m.group(1).strip(), m.group(2).strip()
            try:
                args = json.loads(args_blob)
            except json.JSONDecodeError:
                calls.append(ToolCall(name="", arguments={}, parsed=False, raw=m.group(0)))
                continue
            parsed = _call_from_json(json.dumps({"name": name, "arguments": args}))
            calls.append(parsed if parsed is not None else ToolCall(name="", arguments={}, parsed=False, raw=m.group(0)))
        answer = _MISTRAL_ARGS_CALL.sub("", visible).strip()
        return answer, calls
    stripped = visible.strip()
    direct = _call_from_json(stripped)
    if direct is not None:
        return "", [direct]
    json_calls: list[ToolCall] = []
    for blob in _json_objects(visible):
        parsed = _call_from_json(blob)
        if parsed is not None and parsed.name in TOOL_NAMES:
            json_calls.append(parsed)
    if json_calls:
        return "", json_calls
    return visible, []


def generated_text(tokenizer: Any, token_ids: list[int], eos_ids: list[int] | int | None) -> str:
    """Strip trailing chat terminators while preserving special tool delimiters inside the reply."""
    stops = set(eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids])
    stops.update((tokenizer.pad_token_id, tokenizer.eos_token_id))
    end = len(token_ids)
    while end and token_ids[end - 1] in stops:
        end -= 1
    return tokenizer.decode(token_ids[:end], skip_special_tokens=False)


class CheckpointCompleter:
    """Greedy instruct generation with thinking left off. The weights load on the first call."""

    def __init__(self, checkpoint: str, *, base_checkpoint: str | None = None, local_only: bool = False) -> None:
        self.checkpoint = checkpoint
        self.base_checkpoint = base_checkpoint
        self.local_only = local_only
        self._tokenizer: Any = None
        self._model: Any = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        base_id = adapter_base_id(self.checkpoint)
        source = self.base_checkpoint or base_id or self.checkpoint
        self._tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=True, local_files_only=self.local_only)
        dtype = torch.bfloat16
        try:
            model = AutoModelForCausalLM.from_pretrained(
                source,
                dtype=dtype,
                device_map="cuda",
                trust_remote_code=True,
                local_files_only=self.local_only,
            )
        except ValueError as exc:
            if "Unrecognized" not in str(exc) and "does not support" not in str(exc):
                raise
            from transformers import AutoModelForImageTextToText  # noqa: PLC0415

            model = AutoModelForImageTextToText.from_pretrained(
                source,
                dtype=dtype,
                device_map="cuda",
                trust_remote_code=True,
                local_files_only=self.local_only,
            )
        if base_id is not None:
            from peft import PeftModel  # noqa: PLC0415

            model = PeftModel.from_pretrained(model, self.checkpoint, local_files_only=self.local_only)
        model.eval()
        self._model = model

    def _encode(self, messages: list[dict[str, str]]) -> Any:
        assert self._tokenizer is not None
        rendered_messages = resolve_template_messages(messages)
        kwargs = {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_tensors": "pt",
            "return_dict": True,
        }
        try:
            return self._tokenizer.apply_chat_template(
                rendered_messages,
                tools=list(TOOLS),
                enable_thinking=False,
                **kwargs,
            )
        except TypeError:
            return self._tokenizer.apply_chat_template(rendered_messages, tools=list(TOOLS), **kwargs)

    def __call__(self, messages: list[dict[str, str]], seed: int) -> ModelTurn:
        import torch  # noqa: PLC0415

        self._load()
        assert self._model is not None
        assert self._tokenizer is not None
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        encoded = self._encode(messages)
        encoded = {key: value.to(self._model.device) for key, value in encoded.items() if hasattr(value, "to")}
        prompt_len = int(encoded["input_ids"].shape[-1])
        with torch.inference_mode():
            output = self._model.generate(
                **encoded,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
            )
        new_ids = output[0, prompt_len:]
        text = generated_text(self._tokenizer, new_ids.tolist(), self._model.generation_config.eos_token_id)
        content, calls = parse_generation(text)
        return ModelTurn(content=content, tool_calls=calls, tokens=int(new_ids.shape[-1]))

    def hardware(self) -> str:
        import torch  # noqa: PLC0415

        return torch.cuda.get_device_name(self._model.device)

    def close(self) -> None:
        self._model = None
        self._tokenizer = None
        import gc  # noqa: PLC0415

        import torch  # noqa: PLC0415

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
