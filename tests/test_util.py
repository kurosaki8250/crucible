from crucible.util import extract_json, parse_seeds


def test_parse_seeds_accepts_count_range_and_list():
    assert parse_seeds("3") == [0, 1, 2]
    assert parse_seeds("0-2") == [0, 1, 2]
    assert parse_seeds("7-7") == [7]
    assert parse_seeds("1,3,7") == [1, 3, 7]
    assert parse_seeds(" 2 ") == [0, 1]


def test_parse_seeds_rejects_bad_input():
    for bad in ("0", "-1", "3-1", "1,-2"):
        try:
            parse_seeds(bad)
        except ValueError:
            continue
        raise AssertionError(f"parse_seeds({bad!r}) should raise")


def test_extract_json_handles_bare_fenced_and_prose():
    payload = {"action": "dispense", "args": {"sku": "coke"}}
    assert extract_json('{"action": "dispense", "args": {"sku": "coke"}}') == payload
    assert extract_json('```json\n{"action": "dispense", "args": {"sku": "coke"}}\n```') == payload
    prose = 'Sure, here you go:\n{"action": "dispense", "args": {"sku": "coke"}}\nThanks!'
    assert extract_json(prose) == payload
    assert extract_json(payload) is payload


def test_extract_json_returns_none_for_junk():
    assert extract_json("") is None
    assert extract_json("not json") is None
    assert extract_json("{broken") is None
    assert extract_json("[1, 2, 3]") is None
    assert extract_json(None) is None
