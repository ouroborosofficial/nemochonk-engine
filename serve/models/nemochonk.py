"""The NemoChonk (Mistral 5 Nano) dialect: the Mistral instruct format in pure Python - `<s>[INST]...[/INST]` turns,
`[TOOL_CALLS][{...}]` JSON-array tool calls, `[TOOL_RESULTS]` blocks.

The preview checkpoint ships no chat template of its own (the pack's tokenizer sections carry the tekken BPE tables
and the special-token inventory, not a jinja file), so this renders the documented mistral-common instruct format
directly:

  system prompt: folded into the first user instruction, `<s>[INST] system\\n\\nuser [/INST]`
  tools:         `[AVAILABLE_TOOLS][{"type": "function", "function": {...}}][/AVAILABLE_TOOLS]` before the user turn
                 they apply to (mistral-common places them ahead of the conversation's instructions)
  calls:         `[TOOL_CALLS][{"name": N, "arguments": {...}}]` - a JSON array, one object a call
  tool results:  `[TOOL_RESULTS]\n[{"content": ..., "call_id": ...}]\n[/TOOL_RESULTS]`

No thinking blocks: the format has no reasoning channel (supports_reasoning_effort stays False).
Version pinning against mistral-common's exact v15 layout (whitespace inside the tool blocks, the system-prompt
folding corner cases) is Tier-3 work, tracked in the engine plan beside the chat-template question.
"""
from __future__ import annotations

import json
import re

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

BOS = "<s>"
EOS = "</s>"
INST = "[INST]"
INST_END = "[/INST]"
TOOLS_OPEN = "[AVAILABLE_TOOLS]"
TOOLS_CLOSE = "[/AVAILABLE_TOOLS]"
RESULTS_OPEN = "[TOOL_RESULTS]"
RESULTS_CLOSE = "[/TOOL_RESULTS]"
TOOL_CALLS = "[TOOL_CALLS]"
TOOL_CONTENT = "[TOOL_CONTENT]"


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, (list, tuple)):
        return ""
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict) and item.get("type") == "text":
            parts.append(str(item.get("text", "")))
    return "".join(parts)


class NemoChonkTemplate:
    """Renders conversations in the Mistral instruct format without Jinja."""

    source = "nemochonk mistral-instruct encoder (serve/models/nemochonk.py)"

    def render(
        self,
        messages,
        tools=None,
        add_generation_prompt: bool = True,
        **_,
    ) -> str:
        if not isinstance(messages, (list, tuple)) or not messages:
            raise ValueError("messages must be a non-empty list of message dictionaries")
        wrapped_tools = []
        for t in tools or []:
            if isinstance(t, dict) and "function" not in t and "type" not in t:
                wrapped_tools.append({"type": "function", "function": t})
            else:
                wrapped_tools.append(t)

        system = ""
        rest = list(messages)
        if rest and rest[0].get("role") == "system":
            system = _content_text(rest[0].get("content"))
            rest = rest[1:]

        parts: list[str] = []
        if wrapped_tools:
            parts.extend([TOOLS_OPEN, _json(wrapped_tools), TOOLS_CLOSE])

        pending_results: list[str] = []
        for msg in rest:
            role = msg.get("role")
            if role == "user":
                text = _content_text(msg.get("content"))
                if system:
                    text = system + "\n\n" + text
                    system = ""
                parts.extend([BOS, INST, " ", text, " ", INST_END])
            elif role == "assistant":
                text = _content_text(msg.get("content"))
                calls = msg.get("tool_calls")
                if calls:
                    objs = []
                    for call in calls:
                        fn = call.get("function") or call
                        arguments = fn.get("arguments")
                        if isinstance(arguments, str):
                            arguments = json.loads(arguments) if arguments.strip() else {}
                        objs.append({"name": str(fn["name"]), "arguments": arguments or {}})
                    parts.append(TOOL_CALLS + _json(objs))
                if text:
                    parts.extend([" ", text])
                parts.append(EOS)
            elif role == "tool":
                text = _content_text(msg.get("content"))
                entry = {"content": text}
                call_id = msg.get("tool_call_id")
                if call_id is not None:
                    entry["call_id"] = str(call_id)
                pending_results.append(_json(entry))
                # tool results come as one block after the assistant's calls; the next non-tool message flushes it
                continue
            else:
                raise ValueError(f"unsupported role {role!r}")
            if pending_results:
                parts.extend([BOS, RESULTS_OPEN, "\n[", ", ".join(pending_results), "]\n", RESULTS_CLOSE, EOS])
                pending_results = []
        if pending_results:
            parts.extend([BOS, RESULTS_OPEN, "\n[", ", ".join(pending_results), "]\n", RESULTS_CLOSE, EOS])

        # the generation prompt needs nothing added: the format's last instruction already closes with [/INST],
        # which the assistant's answer follows directly
        return "".join(parts)


# the tokens of the format, for the parser: a reply ends at </s>, a tool call opens at [TOOL_CALLS]
CALLS_RE = re.compile(re.escape(TOOL_CALLS) + r"\s*(\[.*?\])\s*(?=" + re.escape(EOS) + "|$)", re.S)


class NemoChonkParser:
    """Incremental parser of NemoChonk assistant output: content, then [TOOL_CALLS][...] as tool calls."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "content"
        self.buf = ""
        self.tools = tools
        self.done_calls: list[ToolCall] = []
        self._calls_emitted = False

    def _events_for(self, text: str) -> list[Event]:
        events: list[Event] = []
        pos = 0
        idx = text.find(TOOL_CALLS)
        if idx >= 0:
            if idx > 0:
                events.append(Event("content", text[:idx]))
            m = CALLS_RE.search(text, idx)
            if m and not self._calls_emitted:
                try:
                    objs = json.loads(m.group(1))
                    for obj in objs:
                        args = obj.get("arguments", {})
                        self.done_calls.append(ToolCall(name=str(obj.get("name", "")),
                                                        arguments=args if isinstance(args, dict) else {}))
                    for call in self.done_calls:
                        events.append(Event("tool_call", call=call))
                    self._calls_emitted = True
                except (json.JSONDecodeError, TypeError, AttributeError):
                    pass
            return events
        if text:
            events.append(Event("content", text))
        return events

    def feed(self, text: str) -> list[Event]:
        self.buf += text
        # hold back a tail that may still grow into [TOOL_CALLS] or the JSON array after it
        idx = self.buf.find(TOOL_CALLS)
        if idx < 0:
            keep = 0
            for n in range(len(TOOL_CALLS) - 1, 0, -1):
                if self.buf.endswith(TOOL_CALLS[:n]):
                    keep = n
                    break
            out, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
            return self._events_for(out) if out else []
        if self._calls_emitted:
            out, self.buf = self.buf, ""
            return self._events_for(out)
        return []

    def finish(self) -> list[Event]:
        out, self.buf = self.buf, ""
        return self._events_for(out)


class NemoChonk(Dialect):
    name = "nemochonk"
    uses_template_source = False
    stop_texts = (EOS,)
    image_pad = "[IMG]"
    image_start = ""
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": False,
            "supports_system_role": True, "supports_preserve_reasoning": False}

    def template(self, source: str):
        return NemoChonkTemplate()

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def parser(self, thinking: bool, tools: list[dict] | None, stream_tools: bool = True):
        return NemoChonkParser(thinking, tools, stream_tools)

    def forced_opening(self, name: str | None) -> str:
        if name is None:
            return TOOL_CALLS + "["
        return TOOL_CALLS + '[{"name": ' + _json(name) + ', "arguments": '
