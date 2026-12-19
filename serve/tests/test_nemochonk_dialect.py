"""The NemoChonk dialect's exact v15 framing, image marker placement, in-engine vision declaration and reply parser."""
import unittest

from serve.models.nemochonk import MARK_ARGS, MARK_CALLS, NemoChonk, NemoChonkParser, NemoChonkTemplate

SETTINGS = '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
TOOLS_JSON = ('[{"type": "function", "function": {"name": "get_weather", "description": "Get weather", '
              '"parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]')
WEATHER_TOOL = {"name": "get_weather", "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}


class RenderFraming(unittest.TestCase):
    def test_a_text_instruction_matches_mistral_common_v15(self):
        text = NemoChonkTemplate().render([{"role": "user", "content": "hi"}])
        self.assertEqual(text, "<s>" + SETTINGS + "[INST]hi[/INST]")

    def test_system_and_history_match_mistral_common_v15(self):
        text = NemoChonkTemplate().render([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "again"},
        ])
        self.assertEqual(text, "<s>[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT]" + SETTINGS +
                         "[INST]hi[/INST]hello</s>[INST]again[/INST]")

    def test_reasoning_effort_is_written_in_model_settings(self):
        text = NemoChonkTemplate().render([{"role": "user", "content": "hi"}], reasoning_effort="low")
        self.assertIn('[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]', text)

    def test_tools_settings_and_ordering_match_mistral_common_v15(self):
        # the reference encode_chat_completion string for one tool and a weather question
        text = NemoChonkTemplate().render([{"role": "user", "content": "weather in paris?"}], tools=[WEATHER_TOOL])
        self.assertEqual(text, "<s>[AVAILABLE_TOOLS]" + TOOLS_JSON + "[/AVAILABLE_TOOLS]" + SETTINGS +
                         "[INST]weather in paris?[/INST]")

    def test_call_and_result_turns_match_mistral_common_v15(self):
        text = NemoChonkTemplate().render([
            {"role": "user", "content": "weather in paris?"},
            {"role": "assistant", "content": None,
             "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
            {"role": "tool", "content": "sunny, 22C"},
            {"role": "user", "content": "thanks"},
        ], tools=[WEATHER_TOOL])
        self.assertEqual(text, "<s>[AVAILABLE_TOOLS]" + TOOLS_JSON + "[/AVAILABLE_TOOLS]" + SETTINGS +
                         "[INST]weather in paris?[/INST][TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}]</s>"
                         "[TOOL_RESULTS]sunny, 22C[/TOOL_RESULTS][INST]thanks[/INST]")

    def test_parallel_calls_and_results_match_mistral_common_v15(self):
        text = NemoChonkTemplate().render([
            {"role": "user", "content": "both?"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
                {"function": {"name": "get_weather", "arguments": {"city": "London"}}}]},
            {"role": "tool", "content": "sunny"},
            {"role": "tool", "content": "rainy"},
            {"role": "user", "content": "thanks"},
        ], tools=[WEATHER_TOOL])
        self.assertIn("[TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}, "
                      "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"London\"}}]</s>"
                      "[TOOL_RESULTS]sunny[/TOOL_RESULTS][TOOL_RESULTS]rainy[/TOOL_RESULTS]", text)

    def test_reasoning_in_history_is_a_think_block(self):
        text = NemoChonkTemplate().render([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "answer", "reasoning_content": "hmm"},
            {"role": "user", "content": "again"},
        ])
        self.assertEqual(text, "<s>" + SETTINGS + "[INST]hi[/INST][THINK]hmm[/THINK]answer</s>[INST]again[/INST]")

    def test_reasoning_content_and_calls_order_matches_mistral_common_v15(self):
        text = NemoChonkTemplate().render([
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": "let me look", "reasoning_content": "should check",
             "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Oslo"}}}]},
            {"role": "tool", "content": "cold"},
            {"role": "user", "content": "ok"},
        ], tools=[WEATHER_TOOL])
        self.assertIn("[/INST][THINK]should check[/THINK]let me look"
                      "[TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}]</s>"
                      "[TOOL_RESULTS]cold[/TOOL_RESULTS][INST]ok[/INST]", text)


class RenderImages(unittest.TestCase):
    def test_text_then_one_closing_image_is_encoded_image_first(self):
        text = NemoChonkTemplate().render([{"role": "user", "content": [
            {"type": "text", "text": "look "},
            {"type": "image", "source": "picture.png"},
        ]}])
        self.assertEqual(text, "<s>" + SETTINGS + "[INST][IMG]look [/INST]")

    def test_an_image_with_text_after_it_stays_where_it_stands(self):
        text = NemoChonkTemplate().render([{"role": "user", "content": [
            {"type": "text", "text": "look "},
            {"type": "image", "source": "picture.png"},
            {"type": "text", "text": " what is it?"},
        ]}])
        self.assertEqual(text, "<s>" + SETTINGS + "[INST]look [IMG] what is it?[/INST]")

    def test_every_image_part_leaves_one_marker_in_order(self):
        text = NemoChonkTemplate().render([{"role": "user", "content": [
            {"type": "image", "source": "first.png"},
            {"type": "text", "text": " and "},
            {"type": "image", "source": "second.png"},
        ]}])
        self.assertEqual(text, "<s>" + SETTINGS + "[INST][IMG] and [IMG][/INST]")

    def test_openai_and_responses_image_spellings_are_markers(self):
        for part in ({"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                     {"type": "input_image", "image_url": "data:image/png;base64,AA=="}):
            text = NemoChonkTemplate().render([{"role": "user", "content": [part]}])
            self.assertEqual(text, "<s>" + SETTINGS + "[INST][IMG][/INST]")

    def test_the_system_prompt_is_a_system_block_before_an_image(self):
        text = NemoChonkTemplate().render([
            {"role": "system", "content": "answer tersely"},
            {"role": "user", "content": [{"type": "image", "source": "picture.png"},
                                          {"type": "text", "text": "what is it?"}]},
        ])
        self.assertEqual(text, "<s>[SYSTEM_PROMPT]answer tersely[/SYSTEM_PROMPT]" + SETTINGS +
                         "[INST][IMG]what is it?[/INST]")


class Markers(unittest.TestCase):
    def test_the_dialect_declares_in_engine_pixtral_vision(self):
        d = NemoChonk()
        self.assertEqual(d.image_pad, "[IMG]")
        self.assertEqual(d.image_start, "")
        self.assertTrue(d.in_engine_vision)

    def test_the_image_pad_is_a_control_literal_when_the_tokenizer_calls_it_one(self):
        self.assertIn("[IMG]", NemoChonk().literal_tags(["[IMG]"]))

    def test_the_call_tokens_are_marked_controls_with_pinned_marks(self):
        d = NemoChonk()
        self.assertEqual(d.marked_controls, ("[TOOL_CALLS]", "[ARGS]"))
        tags = d.literal_tags(["[TOOL_CALLS]", "[ARGS]", "[IMG]"])
        self.assertEqual(tags["[TOOL_CALLS]"], MARK_CALLS)
        self.assertEqual(tags["[ARGS]"], MARK_ARGS)
        # the generic controls keep their own marks, and no two tags share one
        self.assertEqual(len(set(tags.values())), len(tags))

    def test_the_forced_opening_is_the_v15_call_shape(self):
        self.assertEqual(NemoChonk().forced_opening("get_weather"), '[TOOL_CALLS][{"name": "get_weather", "arguments": ')
        self.assertEqual(NemoChonk().forced_opening(None), "[TOOL_CALLS][")


def parse(chunks, tools=None, stream_tools=True):
    parser = NemoChonkParser(True, tools, stream_tools)
    events = []
    for chunk in chunks:
        events += parser.feed(chunk)
    return events + parser.finish(), parser


class ReplyParser(unittest.TestCase):
    def test_a_thinking_reply_splits_reasoning_from_content(self):
        events, _ = parse(["[THINK]the square is red[/THINK]Red, circle"])
        self.assertEqual([(e.kind, e.text) for e in events],
                         [("reasoning", "the square is red"), ("content", "Red, circle")])

    def test_the_think_tags_can_arrive_in_pieces(self):
        events, parser = parse(["[", "TH", "INK]hmm[/", "TH", "INK]answer"])
        self.assertEqual([(e.kind, e.text) for e in events], [("reasoning", "hmm"), ("content", "answer")])
        self.assertEqual(parser.state, "content")

    def test_a_reply_without_thinking_is_plain_content(self):
        events, _ = parse(["just an answer"])
        self.assertEqual([(e.kind, e.text) for e in events], [("content", "just an answer")])

    def test_a_tool_call_streams_start_args_and_the_call(self):
        events, _ = parse([MARK_CALLS + "get_weather" + MARK_ARGS + '{"city": "Paris"}'])
        kinds = [e.kind for e in events]
        self.assertEqual(kinds, ["tool_start", "tool_args", "tool_call"])
        self.assertEqual(events[0].call.name, "get_weather")
        self.assertEqual(events[1].text, '{"city": "Paris"}')
        self.assertEqual(events[2].call.arguments, {"city": "Paris"})

    def test_a_call_json_can_arrive_piecemeal(self):
        events, _ = parse([MARK_CALLS, "get", "_weather", MARK_ARGS, '{"ci', 'ty":', ' "Par', 'is"}'])
        self.assertEqual(events[-1].kind, "tool_call")
        self.assertEqual(events[-1].call.arguments, {"city": "Paris"})
        pieces = "".join(e.text for e in events if e.kind == "tool_args")
        self.assertEqual(pieces, '{"city": "Paris"}')

    def test_parallel_calls_are_separate_calls(self):
        events, _ = parse([MARK_CALLS + "get_weather" + MARK_ARGS + '{"city": "Paris"}' +
                           MARK_CALLS + "get_weather" + MARK_ARGS + '{"city": "London"}'])
        calls = [e.call for e in events if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls],
                         [("get_weather", {"city": "Paris"}), ("get_weather", {"city": "London"})])

    def test_nested_json_ends_at_its_own_close(self):
        events, _ = parse([MARK_CALLS + "f" + MARK_ARGS + '{"x": 1, "y": [1, 2, {"z": "a"}]}trailing'])
        call = [e for e in events if e.kind == "tool_call"][0].call
        self.assertEqual(call.arguments, {"x": 1, "y": [1, 2, {"z": "a"}]})
        # the text past the JSON value's own end is content
        self.assertIn(("content", "trailing"), [(e.kind, e.text) for e in events])

    def test_thinking_can_run_straight_into_a_call(self):
        events, _ = parse(["[THINK]checking[/THINK]" + MARK_CALLS + "get_weather" + MARK_ARGS + "{}"])
        kinds = [e.kind for e in events]
        self.assertEqual(kinds[0], "reasoning")
        self.assertEqual(events[-1].kind, "tool_call")
        self.assertEqual(events[-1].call.arguments, {})

    def test_literal_text_spelling_the_tags_stays_content(self):
        # no marks: the model wrote the pieces, not the control tokens
        events, _ = parse(["the call opens with [TOOL_CALLS] and args with [ARGS]"])
        self.assertEqual([(e.kind, e.text) for e in events],
                         [("content", "the call opens with [TOOL_CALLS] and args with [ARGS]")])

    def test_a_call_cut_off_streams_no_call_but_closed_args(self):
        events, parser = parse([MARK_CALLS + "get_weather" + MARK_ARGS + '{"city": "Par'])
        self.assertNotIn("tool_call", [e.kind for e in events])
        pieces = "".join(e.text for e in events if e.kind == "tool_args")
        import json
        self.assertEqual(json.loads(pieces), {"city": "Par"})   # the streamed prefix is closed into valid JSON

    def test_malformed_markup_is_content_as_written(self):
        events, _ = parse([MARK_CALLS + MARK_ARGS + '{"x": 1}after'])
        self.assertEqual([(e.kind, e.text) for e in events],
                         [("content", '[TOOL_CALLS][ARGS]{"x": 1}after')])

    def test_without_stream_tools_only_the_call_is_told(self):
        events, _ = parse([MARK_CALLS + "get_weather" + MARK_ARGS + '{"city": "Paris"}'], stream_tools=False)
        self.assertEqual([e.kind for e in events], ["tool_call"])

# --------------------------------------------------------------------------- pre-v11 wire form
# The production model reliably writes `[{"name":..., "arguments":...}]` after the [TOOL_CALLS]
# mark instead of canonical name[ARGS]json (observed live across temperatures and reasoning efforts,
# few-shot resistant). The parser reads both.


class PreV11WireForm(unittest.TestCase):
    def test_array_single_call(self):
        events, _ = parse([MARK_CALLS + '[{"name": "get_weather", "arguments": {"city": "Paris"}}]'])
        calls = [e for e in events if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].call.name, "get_weather")
        self.assertEqual(calls[0].call.arguments, {"city": "Paris"})

    def test_array_two_calls(self):
        events, _ = parse([MARK_CALLS + '[{"name": "a", "arguments": {}}, {"name": "b", "arguments": {"x": 1}}]'])
        calls = [e for e in events if e.kind == "tool_call"]
        self.assertEqual([c.call.name for c in calls], ["a", "b"])
        self.assertEqual(calls[1].call.arguments, {"x": 1})

    def test_bare_object(self):
        events, _ = parse([MARK_CALLS + '{"name": "search_files", "arguments": {"pattern": "README*"}}'])
        calls = [e for e in events if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].call.arguments, {"pattern": "README*"})

    def test_chunked_small(self):
        wire = MARK_CALLS + '[{"name": "search_files", "arguments": {"pattern": "x"}}]'
        events, _ = parse([wire[i:i + 3] for i in range(0, len(wire), 3)])
        calls = [e for e in events if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].call.name, "search_files")

    def test_canonical_format_still_parses(self):
        events, _ = parse([MARK_CALLS + 'search_files' + MARK_ARGS + '{"pattern": "y"}'])
        calls = [e for e in events if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].call.arguments, {"pattern": "y"})

    def test_repeated_entries_without_commas_truncated(self):
        # the engine grammar joins repetitions with whitespace alone, and the model does repeat them; every
        # completed entry is a call, the array never closing or parting its entries changes nothing
        entry = '{"name": "search_files", "arguments": {"pattern": "*.log", "path": "/var"}}'
        events, _ = parse([MARK_CALLS + "[" + entry + " " + entry + " " + entry])
        calls = [e for e in events if e.kind == "tool_call"]
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0].call.arguments, {"pattern": "*.log", "path": "/var"})

    def test_repeated_entries_with_commas_truncated(self):
        entry = '{"name": "a", "arguments": {"x": 1}}'
        events, _ = parse([MARK_CALLS + "[" + entry + "," + entry + ","])
        calls = [e for e in events if e.kind == "tool_call"]
        self.assertEqual(len(calls), 2)

    def test_completed_entry_survives_degenerate_tail(self):
        # the live failure of 2026-12-19: the array closed whole, then the model wrote the calls mark and the
        # tool's name over and over; the completed call must stand and the tail reads as the answer's text
        wire = (MARK_CALLS + '[{"name": "search_files", "arguments": {"pattern": "*.log"}}]'
                + MARK_CALLS + "search_files")
        events, _ = parse([wire])
        calls = [e for e in events if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].call.name, "search_files")

    def test_truncated_first_entry_is_closed_out(self):
        events, _ = parse([MARK_CALLS + '[{"name": "search_files", "arguments": {"pattern": "*.lo'])
        calls = [e for e in events if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].call.arguments, {"pattern": "*.lo"})

    def test_a_broken_dangling_key_is_amputated_not_fatal(self):
        # a corruption inside the entry's last key (the live single-quote slip) never closes its string; the
        # finish-time close drops the dangling piece and the complete prefix of the arguments still ships
        wire = MARK_CALLS + '[{"name": "search_files", "arguments": {"pattern": "*.log", "path\': \'/var\'}}]'
        events, _ = parse([wire])
        calls = [e for e in events if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].call.arguments, {"pattern": "*.log"})


if __name__ == "__main__":
    unittest.main()
