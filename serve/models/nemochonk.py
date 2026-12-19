"""The NemoChonk (Mistral 5 Nano) dialect: the mistral-common v15 instruct format in pure Python.

The preview checkpoint ships no chat template of its own (the pack's tokenizer sections carry the tekken BPE tables
and the special-token inventory, not a jinja file), so this renders the v15 instruct encoding exactly as
mistral-common's tokenizer does (its version is `v15` in tekken.json):

  system prompt: `<s>[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT]` ahead of the first instruction
  tools:         `[AVAILABLE_TOOLS][{"type": "function", "function": {...}}][/AVAILABLE_TOOLS]` before the settings
  settings:      `[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]` before the first `[INST]`; the
                 builder in tekken.json accepts low, high and max and defaults to high, so thinking off renders as
                 low, the format's minimum (there is no true off)
  user turns:    `[INST]text[/INST]`, no spaces inside the brackets
  assistant:     `[THINK]reasoning[/THINK]content[TOOL_CALLS]name[ARGS]{"json": "args"}</s>` - the think block when
                 the turn reasoned, one `[TOOL_CALLS]name[ARGS]json` per call, then `</s>`
  tool results:  one `[TOOL_RESULTS]content[/TOOL_RESULTS]` block per result, in the calls' order

The reply parser reads `[TOOL_CALLS]` and `[ARGS]` as the Detokenizer's marks of their control tokens (the dialect's
marked_controls), so text the model writes that merely spells them stays text. `[THINK]` and `[/THINK]` are not
control tokens in the tekken inventory (is_control false): they are single tokens of their own and arrive as their
literal text, which no ordinary text can spell (the tokenizer reads it as the tokens either way).
"""
from __future__ import annotations

import json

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
TOOL_ARGS = "[ARGS]"
SYSTEM_OPEN = "[SYSTEM_PROMPT]"
SYSTEM_CLOSE = "[/SYSTEM_PROMPT]"
SETTINGS_OPEN = "[MODEL_SETTINGS]"
SETTINGS_CLOSE = "[/MODEL_SETTINGS]"
THINK_OPEN = "[THINK]"
THINK_CLOSE = "[/THINK]"

# the marks the Detokenizer writes for the call control tokens, pinned here so the parser knows them: the dialect's
# literal_tags pins the same, clear of the CONTROL_MARK0 run the tokenizer's other control tokens take (the tekken inventory
# caps its special tokens at 1000, and CONTROL_MARK0 + 1000 is below these)
MARK_CALLS = "\U000F1400"
MARK_ARGS = "\U000F1401"
PINNED_MARKS = {TOOL_CALLS: MARK_CALLS, TOOL_ARGS: MARK_ARGS}
MARK_TEXT = {MARK_CALLS: TOOL_CALLS, MARK_ARGS: TOOL_ARGS}

# debug: NEMOCHONK_PARSER_TRACE=<path> writes every delta the reply parser is fed and every event it emits,
# the ground truth of the model's wire form (the control-token marks spelled out) for the tool-call pipeline
import os as _os

_TRACE = _os.environ.get("NEMOCHONK_PARSER_TRACE")


def _trace(parser, what: str, text: str) -> None:
    try:
        spelled = text.replace(MARK_CALLS, "<MARK_CALLS>").replace(MARK_ARGS, "<MARK_ARGS>")
        with open(_TRACE, "a", encoding="utf-8") as f:
            f.write(f"{id(parser):x} {what} {parser.state}/{getattr(parser, 'sub', '-')}"
                    f"{' arr' if getattr(parser, 'arr_mode', False) else ''} {spelled!r}\n")
    except Exception:
        pass


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def _is_text_part(item) -> bool:
    return isinstance(item, dict) and item.get("type") in ("text", "input_text")


def _is_image_part(item) -> bool:
    return isinstance(item, dict) and item.get("type") in ("image", "image_url", "input_image")


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, (list, tuple)):
        return ""
    # mistral-common's compatibility rule: text chunks followed by one closing image are encoded image-first.
    # An image already first, or one with text after it, stays exactly where the content list puts it.
    if len(content) >= 2 and _is_image_part(content[-1]) and all(_is_text_part(x) for x in content[:-1]):
        content = [content[-1], *content[:-1]]
    parts: list[str] = []
    for item in content:
        if _is_text_part(item):
            parts.append(str(item.get("text", "")))
        elif _is_image_part(item):
            parts.append("[IMG]")
    return "".join(parts)


def _model_settings(reasoning_effort=None, enable_thinking=True, **_) -> str:
    """The first instruction's model-settings block; mistral-common defaults Nano to high. Thinking off is the
    format's minimum, low: the settings builder accepts no true off (`accepts_none` only defaults an absent effort)."""
    effort = reasoning_effort or ("low" if enable_thinking is False else "high")
    if not isinstance(effort, str) or effort.lower() not in ("low", "high", "max"):
        raise ValueError("reasoning_effort must be one of low, high or max")
    settings = {"reasoning_effort": effort.lower()}
    return SETTINGS_OPEN + _json(settings) + SETTINGS_CLOSE


class NemoChonkTemplate:
    """Renders conversations in the Mistral v15 instruct format without Jinja."""

    source = "nemochonk mistral-instruct encoder (serve/models/nemochonk.py)"

    def render(
        self,
        messages,
        tools=None,
        add_generation_prompt: bool = True,
        **kwargs,
    ) -> str:
        if not isinstance(messages, (list, tuple)) or not messages:
            raise ValueError("messages must be a non-empty list of message dictionaries")
        wrapped_tools = []
        for t in tools or []:
            if isinstance(t, dict) and "function" not in t and "type" not in t:
                wrapped_tools.append({"type": "function", "function": t})
            else:
                wrapped_tools.append(t)

        parts: list[str] = [BOS]
        first_user = True
        for msg in messages:
            role = msg.get("role")
            if role == "system":
                parts.extend([SYSTEM_OPEN, _content_text(msg.get("content")), SYSTEM_CLOSE])
            elif role == "user":
                if first_user:
                    if wrapped_tools:
                        parts.extend([TOOLS_OPEN, _json(wrapped_tools), TOOLS_CLOSE])
                    parts.append(_model_settings(**kwargs))
                    first_user = False
                parts.extend([INST, _content_text(msg.get("content")), INST_END])
            elif role == "assistant":
                reasoning = msg.get("reasoning_content")
                if reasoning:
                    parts.extend([THINK_OPEN, str(reasoning), THINK_CLOSE])
                text = _content_text(msg.get("content"))
                if text:
                    parts.append(text)
                entries = []
                for call in msg.get("tool_calls") or []:
                    fn = call.get("function") or call
                    arguments = fn.get("arguments")
                    if isinstance(arguments, str):
                        try:
                            arguments = json.loads(arguments) if arguments.strip() else {}
                        except json.JSONDecodeError:
                            pass
                    entries.append({"name": str(fn["name"]), "arguments": arguments if arguments is not None else {}})
                if entries:
                    # the wire form the model writes and the engine's grammar constrains to (mistral's pre-v11
                    # shape, adapter.cpp): one [TOOL_CALLS] block whose array holds every call of the turn
                    parts.extend([TOOL_CALLS, _json(entries)])
                parts.append(EOS)
            elif role == "tool":
                parts.extend([RESULTS_OPEN, _content_text(msg.get("content")), RESULTS_CLOSE])
            else:
                raise ValueError(f"unsupported role {role!r}")
        if first_user:
            raise ValueError("messages must contain a user instruction")

        # the generation prompt needs nothing added: the format's last instruction already closes with [/INST],
        # which the assistant's answer follows directly
        return "".join(parts)


def _unmark(text: str) -> str:
    """The text as the client reads it: a control-token mark that ended up in it (a call abandoned as malformed)
    is the token's spelling."""
    if MARK_CALLS in text or MARK_ARGS in text:
        for mark, tag in MARK_TEXT.items():
            text = text.replace(mark, tag)
    return text


def _arr_scan(text: str):
    """Scan the array text of the pre-v11 wire form (leading `[`): the complete top-level entry objects as (start,
    end) spans, the index the array's own `]` closed at (-1 while it is open), and the start of the entry object
    still open at the end (-1 when none). Strings and escapes are honored strictly (only `"` quotes); a malformed
    entry simply never completes, its text left for the finish-time salvage. Entries need no separators: the engine
    grammar joins repetitions with whitespace alone, and each object is read on its own."""
    spans: list[tuple[int, int]] = []
    depth = 0
    in_str = False
    esc = False
    start = -1
    closed_at = -1
    for i, c in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c in "[{":
            depth += 1
            if depth == 2 and c == "{" and start < 0:
                start = i
        elif c in "]}":
            if depth == 2 and c == "}" and start >= 0:
                spans.append((start, i + 1))
                start = -1
            depth -= 1
            if depth == 0:
                closed_at = i
                break
    return spans, closed_at, start


def _arr_entry_call(text: str) -> "ToolCall | None":
    """One array entry object of the pre-v11 wire form as a ToolCall: `{"name":..., "arguments":...}`, the
    arguments an object (a string holding json is read too); None when the object parses to nothing callable."""
    try:
        entry = json.loads(text)
    except ValueError:
        return None
    if not isinstance(entry, dict) or ("name" not in entry and "arguments" not in entry):
        return None
    ename = entry.get("name")
    eargs = entry.get("arguments")
    if eargs is None:
        eargs = {}
    elif isinstance(eargs, str):
        try:
            eargs = json.loads(eargs) if eargs.strip() else {}
        except ValueError:
            eargs = {}
    if not isinstance(eargs, dict):
        eargs = {}
    return ToolCall(name=ename if isinstance(ename, str) else "", arguments=eargs)


class NemoChonkParser:
    """Incremental parser of the v15 reply: an optional `[THINK]` block of reasoning, the answer's text, and
    `[TOOL_CALLS]name[ARGS]json` calls, one after another. `state` is "between" (the reply or a call may still
    open), "reasoning", "content" or "call"; the server reads it for the thinking budget and the forced call.

    The call tokens arrive as their marks (the dialect's marked_controls); everything the marks never touch that
    only spells them is text. The arguments' end is the JSON value's own end, which a JsonPrefix reads as it
    streams: neither a following call nor the turn's end needs to arrive first."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "between"
        self.buf = ""
        self.stream_tools = stream_tools
        self.tools = tools
        self.sub = "name"               # inside a call: name | args
        self.call: ToolCall | None = None
        self.name = ""
        self.raw = ""                   # the arguments' text so far
        self.streamed = 0               # characters of them already streamed
        self.json = None                # the JsonPrefix reading them
        self.fed = 0                    # characters of them fed to it

    # ------------------------------------------------------------------ helpers
    def _content(self, out: list, text: str, kind: str = "content") -> None:
        if text:
            out.append(Event(kind, _unmark(text)))

    def _open_call(self, out: list) -> None:
        self.state, self.sub = "call", "name"
        self.name, self.raw, self.streamed, self.fed = "", "", 0, 0
        self.json = frontend.JsonPrefix()
        self.call = None
        self.arr_mode = False           # pre-v11 wire form: `[{"name":..., "arguments":...}]` after the marker
        self.arr_done = False
        self.arr_pos = 0                # entries of the array already emitted

    def _malformed(self, out: list, head: str) -> None:
        """A call shape the format never writes: the markup read so far is the answer's text, as written."""
        self._content(out, head + self.raw + self.buf)
        self.buf, self.raw = "", ""
        self.state = "content"
        self.call = None

    def _arr_flush(self, out: list) -> bool:
        """The array wire form's salvage: every entry object complete but never emitted yet still goes out, and the
        entry left open is closed where its json allows (a dangling key or value is amputated, the way a truncated
        canonical call's arguments are). True when anything was emitted."""
        spans, _closed_at, pending = _arr_scan(self.raw)
        emitted = False
        if len(spans) > self.arr_pos:
            for start, end in spans[self.arr_pos:]:
                c = _arr_entry_call(self.raw[start:end])
                if c is not None:
                    out.append(Event("tool_call", call=c))
                    emitted = True
            self.arr_pos = len(spans)
        if pending >= 0:
            fragment = self.raw[pending:]
            probe = frontend.JsonPrefix()
            probe.feed(fragment)
            if probe.safe and probe.closer:
                c = _arr_entry_call(fragment[:probe.safe] + probe.closer)
                if c is not None:
                    out.append(Event("tool_call", call=c))
                    emitted = True
        return emitted

    # ------------------------------------------------------------------ text outside a call
    def _between(self, out: list) -> bool:
        buf = self.buf
        if not buf:
            return False
        if buf.startswith(MARK_CALLS):
            self.buf = buf[len(MARK_CALLS):]
            self._open_call(out)
            return True
        if buf.startswith(THINK_OPEN):
            self.buf, self.state = buf[len(THINK_OPEN):], "reasoning"
            return True
        if THINK_OPEN.startswith(buf):
            return False                # the tag still arriving
        self.state = "content"          # anything else is the answer's text; a leading piece of the tag included
        return True

    def _reasoning(self, out: list) -> bool:
        buf = self.buf
        if not buf:
            return False
        end, calls = buf.find(THINK_CLOSE), buf.find(MARK_CALLS)
        if end >= 0 and (calls < 0 or end < calls):
            self._content(out, buf[:end], "reasoning")
            self.buf, self.state = buf[end + len(THINK_CLOSE):], "content"
            return True
        if calls >= 0:                  # the thinking ran straight into a call, never closing
            self._content(out, buf[:calls], "reasoning")
            self.buf = buf[calls + len(MARK_CALLS):]
            self._open_call(out)
            return True
        keep = frontend.hold_back(buf, (THINK_CLOSE,))
        if len(buf) > keep:
            self._content(out, buf[:len(buf) - keep], "reasoning")
            self.buf = buf[len(buf) - keep:]
        return False

    def _text(self, out: list) -> bool:
        buf = self.buf
        if not buf:
            return False
        calls = buf.find(MARK_CALLS)
        if calls >= 0:
            self._content(out, buf[:calls])
            self.buf = buf[calls + len(MARK_CALLS):]
            self._open_call(out)
            return True
        self._content(out, buf)
        self.buf = ""
        return False

    # ------------------------------------------------------------------ a call
    def _call(self, out: list) -> bool:
        if self.sub == "name" and not self.arr_mode:
            # pre-v11 wire form detection: the model writes `[` or `{` straight after the marker - a json
            # array (or bare object) of {"name", "arguments"} calls instead of canonical name[ARGS]json.
            # What it never writes canonically is a name starting with a bracket or brace, so the first
            # non-space character decides.
            probe = self.buf.lstrip()
            if probe[:1] in ("[", "{"):
                skipped = len(self.buf) - len(probe)
                self.arr_mode = True
                self.sub = "args"
                self.raw = ""
                self.fed = 0
                self.buf = probe
                return True
            at = self.buf.find(MARK_ARGS)
            if at < 0:
                if MARK_CALLS in self.buf:              # a second opener where the args belong: the first is text
                    head, self.buf = self.buf.split(MARK_CALLS, 1)
                    self._content(out, TOOL_CALLS + head)
                    self._open_call(out)
                    return True
                return False
            self.name = self.buf[:at].strip()
            self.buf = self.buf[at + len(MARK_ARGS):]
            self.sub = "args"
            if not self.name:
                self._malformed(out, TOOL_CALLS + TOOL_ARGS)
                return True
            self.call = ToolCall(name=_unmark(self.name), arguments={})
            if self.stream_tools:
                out.append(Event("tool_start", call=self.call))
            return True
        # sub == "args": the JSON value streams until it closes whole
        self.raw += self.buf
        self.buf = ""
        if self.arr_mode and self.raw[:1] == "[":
            # the array wire form: every entry object is a call of its own, emitted the moment its `}` closes -
            # the array itself may repeat entries (the engine grammar joins them with whitespace, no commas),
            # close late or never, or break mid-entry; none of that may hold a completed entry back or eat it.
            mark = self.raw.find(MARK_CALLS)
            if mark >= 0:
                # a calls mark inside an unclosed array is never the format's: the model broke out of its json
                # (the live single-quote slip: a key's closing quote never comes, the string swallows the array's
                # end) and degenerated. The array is done for: what it holds is salvaged like at the turn's end,
                # and tool_end stops the generation before the degenerate tail burns the budget.
                self.raw = self.raw[:mark]
                self._arr_flush(out)
                self.buf = ""
                self.raw, self.arr_mode = "", False
                self.state = "content"
                self.call = None
                out.append(Event("tool_end"))
                return True
            spans, closed_at, _pending = _arr_scan(self.raw)
            if len(spans) > self.arr_pos:
                for start, end in spans[self.arr_pos:]:
                    c = _arr_entry_call(self.raw[start:end])
                    if c is not None:
                        out.append(Event("tool_call", call=c))
                self.arr_pos = len(spans)
                return True
            if closed_at >= 0:
                # the array closed with no new entry: the turn's calls are complete (the wire form writes exactly
                # one array of them before `</s>`), and whatever followed is the answer's text or degeneration
                self.buf = self.raw[closed_at + 1:] + self.buf
                self.raw, self.arr_mode = "", False
                self.state = "content"
                self.call = None
                out.append(Event("tool_end"))
                return True
            return False
        self.json.feed(self.raw[self.fed:])
        self.fed = len(self.raw)
        if self.json.state == "bad":
            self._malformed(out, TOOL_CALLS + self.name + TOOL_ARGS)
            return True
        if self.stream_tools and self.json.safe > self.streamed:
            out.append(Event("tool_args", self.raw[self.streamed:self.json.safe], call=self.call))
            self.streamed = self.json.safe
        if self.json.state != "end":
            return False
        end = self.json.safe                # the value's own end: what follows is not the call's
        rest, self.raw = self.raw[end:], self.raw[:end]
        self.buf = rest + self.buf
        if self.arr_mode:
            # the pre-v11 wire form: one json array (or bare object) of {"name", "arguments"} entries.
            try:
                parsed = json.loads(self.raw)
            except ValueError:
                parsed = None
            entries = parsed if isinstance(parsed, list) else [parsed] if isinstance(parsed, dict) else []
            calls = []
            for entry in entries:
                if not isinstance(entry, dict) or ("name" not in entry and "arguments" not in entry):
                    continue
                ename = entry.get("name")
                eargs = entry.get("arguments")
                if eargs is None:
                    eargs = {}
                elif isinstance(eargs, str):
                    try:
                        eargs = json.loads(eargs) if eargs.strip() else {}
                    except ValueError:
                        eargs = {}
                if not isinstance(eargs, dict):
                    eargs = {}
                calls.append(ToolCall(name=ename if isinstance(ename, str) else "", arguments=eargs))
            self.raw, self.arr_mode = "", False
            if not calls:
                self._malformed(out, TOOL_CALLS)
                return True
            self.state = "content"
            self.call = None
            for c in calls:
                out.append(Event("tool_call", call=c))
            return True
        try:
            args = json.loads(self.raw)
        except ValueError:
            args = {}
        if not isinstance(args, dict):
            args = {}
        out.append(Event("tool_call", call=ToolCall(name=self.call.name, arguments=args, id=self.call.id)))
        self.call = None
        self.state = "content"
        return True

    # ------------------------------------------------------------------ interface
    def feed(self, delta: str) -> list[Event]:
        if _TRACE:
            _trace(self, "feed", delta)
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.state == "between":
                more = self._between(out)
            elif self.state == "reasoning":
                more = self._reasoning(out)
            elif self.state == "call":
                more = self._call(out)
            else:
                more = self._text(out)
            if not more:
                if _TRACE and out:
                    _trace(self, "events", "|".join(f"{e.kind}:{(e.text or '')[:40]!r}call={e.call.name if e.call else None}" for e in out))
                return out

    def finish(self) -> list[Event]:
        """End of generation: flush what is held. A call cut off mid-way is no call: the arguments it streamed are
        closed into valid JSON where they can be, and the markup of one that never went anywhere is text."""
        if _TRACE:
            _trace(self, "finish", self.buf + ("|raw:" + self.raw[-80:] if getattr(self, "raw", "") else ""))
        out: list[Event] = []
        if self.state == "call":
            if self.sub == "name":
                self._content(out, TOOL_CALLS + self.buf)
            elif self.arr_mode and self.raw[:1] == "[":
                # the array wire form cut off by the generation's end: what it holds is salvaged - entries complete
                # but never emitted still go out, the entry left open is closed where its json allows
                self.raw += self.buf
                spans, _closed_at, _pending = _arr_scan(self.raw)
                if not self._arr_flush(out) and not spans:
                    self._content(out, TOOL_CALLS + self.raw)
            else:
                self.raw += self.buf
                whole = self.json.state == "end"
                if whole:
                    try:
                        args = json.loads(self.raw[:self.json.safe])
                    except ValueError:
                        args = {}
                    if not isinstance(args, dict):
                        args = {}
                    out.append(Event("tool_call", call=ToolCall(name=self.call.name, arguments=args,
                                                                id=self.call.id)))
                elif self.stream_tools and self.call is not None:
                    close = self.json.closer if self.streamed else "{}"
                    if close:
                        out.append(Event("tool_args", close, call=self.call))
        elif self.state == "reasoning":
            self._content(out, self.buf, "reasoning")
        else:
            self._content(out, self.buf)
        self.buf = ""
        return out


class NemoChonk(Dialect):
    name = "nemochonk"
    uses_template_source = False
    stop_texts = (EOS,)
    image_pad = "[IMG]"
    image_start = ""
    in_engine_vision = True
    reasoning_close = THINK_CLOSE
    # after a forced close the reply must answer, not deliberate again: the [THINK] control token is one id,
    # so banning it by text is exact (the budget death spiral otherwise reads close -> reopen -> deliberate)
    reasoning_ban = THINK_OPEN
    marked_controls = (TOOL_CALLS, TOOL_ARGS)
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": False}

    def effort_level(self, level):
        if isinstance(level, int):
            raise ValueError("reasoning_effort must be one of low, high or max")
        effort = str(level).lower()
        if effort not in ("low", "medium", "high", "max"):
            raise ValueError("reasoning_effort must be one of low, high or max")
        return "high" if effort == "medium" else effort

    def template(self, source: str):
        return NemoChonkTemplate()

    def literal_tags(self, controls):
        tags = {**frontend.literal_tags(controls), **PINNED_MARKS}
        return dict(sorted(tags.items(), key=lambda t: -len(t[0])))

    def parser(self, thinking: bool, tools: list[dict] | None, stream_tools: bool = True):
        return NemoChonkParser(thinking, tools, stream_tools)

    def forced_opening(self, name: str | None) -> str:
        # the array wire form (see the template): a forced call opens the block, the array and its first entry,
        # and the model writes the arguments' json; the grammar closes object and array behind them
        if name is None:
            return TOOL_CALLS + "["
        return TOOL_CALLS + '[{"name": ' + _json(str(name)) + ', "arguments": '
