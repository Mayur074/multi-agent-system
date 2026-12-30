import json

import pytest

from mas.llm import extract_text_tool_calls, parse_arguments


def test_valid_json_needs_no_repair():
    p = parse_arguments('{"q": "x", "k": 3}')
    assert p.ok and p.arguments == {"q": "x", "k": 3} and p.repairs == ()


def test_dict_passes_through():
    assert parse_arguments({"a": 1}).arguments == {"a": 1}


@pytest.mark.parametrize("raw", [None, "", "   \n"])
def test_empty_means_no_arguments(raw):
    p = parse_arguments(raw)
    assert p.ok and p.arguments == {} and p.repairs == ("empty",)


def test_double_encoded():
    p = parse_arguments(json.dumps(json.dumps({"a": 1})))
    assert p.arguments == {"a": 1} and p.repairs == ("double_encoded",)


def test_json_string_that_is_not_an_object_is_an_error():
    assert "a string" in parse_arguments('"hello"').error


@pytest.mark.parametrize(("raw", "kind"), [("[1, 2]", "an array"), ("3", "a number")])
def test_non_object_json_is_an_error(raw, kind):
    p = parse_arguments(raw)
    assert not p.ok and kind in p.error and p.arguments == {}


def test_code_fence():
    p = parse_arguments('```json\n{"a": 1}\n```')
    assert p.arguments == {"a": 1} and p.repairs == ("code_fence",)


def test_code_fence_without_language_tag():
    assert parse_arguments('```\n{"a": 1}\n```').arguments == {"a": 1}


def test_surrounding_text():
    p = parse_arguments('Sure! Here are the arguments: {"a": 1} Let me know.')
    assert p.arguments == {"a": 1} and p.repairs == ("surrounding_text",)


def test_trailing_commas_in_objects_and_arrays():
    p = parse_arguments('{"a": [1, 2,], "b": {"c": 3,},}')
    assert p.arguments == {"a": [1, 2], "b": {"c": 3}} and p.repairs == ("trailing_comma",)


def test_comma_inside_a_string_is_left_alone():
    p = parse_arguments('{"text": "a, }", "n": 1,}')
    assert p.arguments == {"text": "a, }", "n": 1}


def test_python_literals_outside_strings_only():
    p = parse_arguments('{"exact": True, "page": None, "note": "True story", "flag": False}')
    assert p.arguments == {"exact": True, "page": None, "note": "True story", "flag": False}
    assert p.repairs == ("python_literals",)


def test_literal_names_inside_identifiers_are_not_replaced():
    # "NoneType" must not become "nullType"; this stays invalid and falls through.
    assert not parse_arguments("{NoneType: 1}").ok


def test_fence_plus_trailing_comma_records_both():
    p = parse_arguments('```json\n{"query": "Eiffel", "k": 3,}\n```')
    assert p.arguments == {"query": "Eiffel", "k": 3}
    assert p.repairs == ("code_fence", "trailing_comma")


def test_single_quoted_python_dict():
    p = parse_arguments("{'query': \"it's\", 'k': 2, 'ok': True}")
    assert p.arguments == {"query": "it's", "k": 2, "ok": True}
    assert p.repairs[-1] == "python_dict"


def test_python_dict_with_non_json_values_is_rejected():
    # A tuple or a set can't come from JSON; refuse rather than guess.
    assert not parse_arguments("{'a': (1, 2)}").ok
    assert not parse_arguments("{'a': {1, 2}}").ok
    assert not parse_arguments("{1: 'a'}").ok


def test_literal_eval_never_runs_code():
    p = parse_arguments("{'a': __import__('os').getcwd()}")
    assert not p.ok


def test_truncated_object_is_not_completed():
    p = parse_arguments('{"query": "Eiffel Tower architect", "k": ')
    assert not p.ok and "cut off" in p.error and p.arguments == {}


def test_no_object_at_all():
    p = parse_arguments("search for the Eiffel tower")
    assert not p.ok and "no JSON object" in p.error


def test_nan_is_rejected_like_strict_json():
    assert not parse_arguments('{"x": NaN}').ok


def test_braces_inside_strings_do_not_confuse_the_scanner():
    p = parse_arguments('note {"code": "if (x) { y }", "n": 1} end')
    assert p.arguments == {"code": "if (x) { y }", "n": 1}


def test_escaped_quotes_inside_strings():
    p = parse_arguments(r'{"s": "say \"hi\", }", "n": 2,}')
    assert p.arguments == {"s": 'say "hi", }', "n": 2}


def test_long_garbage_error_is_previewed_not_dumped():
    p = parse_arguments("x" * 5000)
    assert len(p.error) < 200


def test_text_tool_calls_extracted():
    text = 'Let me add.\n<tool_call>\n{"name": "add", "arguments": {"a": 1, "b": 2}}\n</tool_call>'
    rest, calls = extract_text_tool_calls(text)
    assert rest == "Let me add."
    assert [(n, p.arguments) for n, p in calls] == [("add", {"a": 1, "b": 2})]


def test_several_text_tool_calls_in_order_with_string_arguments():
    text = (
        '<tool_call>{"name": "a", "arguments": "{\\"x\\": 1}"}</tool_call>'
        '<tool_call>{"name": "b", "parameters": {"y": 2}}</tool_call>'
    )
    rest, calls = extract_text_tool_calls(text)
    assert rest == ""
    assert [(n, p.arguments) for n, p in calls] == [("a", {"x": 1}), ("b", {"y": 2})]


def test_text_tool_call_without_name_stays_in_text():
    text = '<tool_call>{"arguments": {}}</tool_call>'
    rest, calls = extract_text_tool_calls(text)
    assert calls == [] and rest == text


def test_text_tool_call_with_bad_arguments_type_is_an_error():
    _, calls = extract_text_tool_calls('<tool_call>{"name": "a", "arguments": [1]}</tool_call>')
    assert calls[0][0] == "a" and not calls[0][1].ok


def test_text_tool_call_repairs_carry_over():
    _, calls = extract_text_tool_calls(
        '<tool_call>{"name": "a", "arguments": {"x": 1},}</tool_call>'
    )
    assert calls[0][1].arguments == {"x": 1} and "trailing_comma" in calls[0][1].repairs
