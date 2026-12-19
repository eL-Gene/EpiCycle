"""The handle rules of the region folder: stack ids, target names, the path budget.

A handle is one ASCII letter or digit, then up to 31 letters, digits, ``_`` or ``-``;
unique ignoring case within its parent folder; never a reserved folder word or a
Windows device name.  Napari-free.
"""

from __future__ import annotations

import sys

import pytest

from packages.epicycle_io import regions_ids as ids
from packages.epicycle_io.regions_ids import (
    InvalidHandleError,
    PathBudgetError,
    check_path_budget,
    is_reserved,
    make_stack_id,
    make_target_id,
    validate_handle,
)


# -- the pattern -------------------------------------------------------------

@pytest.mark.parametrize("good", ["a", "A1", "stack_01", "cells-2", "x" * 32, "0abc"])
def test_valid_handles_pass(good):
    assert validate_handle(good) == good


@pytest.mark.parametrize("bad", ["", "_a", "-a", "a b", "a/b", "a.b", "é", "x" * 33, "a\\b"])
def test_invalid_handles_are_refused(bad):
    with pytest.raises(InvalidHandleError):
        validate_handle(bad)


@pytest.mark.parametrize("word", ["geometry", "pairings", "tables", "trash", "regions",
                                  "CON", "prn", "Aux", "nul", "COM1", "com9", "LPT1", "lpt9"])
def test_reserved_words_and_device_names_are_refused_in_any_case(word):
    assert is_reserved(word)
    with pytest.raises(InvalidHandleError):
        validate_handle(word)


def test_validate_refuses_a_case_folded_duplicate():
    with pytest.raises(InvalidHandleError):
        validate_handle("Cells", taken=["cells"])
    assert validate_handle("cells2", taken=["cells"]) == "cells2"


# -- the default id from a file stem ----------------------------------------

def test_every_other_character_becomes_underscore():
    assert make_stack_id("my stack (1).v2", []) == "my_stack__1__v2"


def test_non_ascii_letters_become_underscore():
    assert make_stack_id("zébra", []) == "z_bra"


@pytest.mark.parametrize("stem,expected", [("_merged", "s_merged"), ("-x", "s-x"), ("__", "s__")])
def test_a_leading_character_that_is_not_a_letter_or_digit_gets_a_prefix(stem, expected):
    assert make_stack_id(stem, []) == expected


def test_an_empty_name_gets_a_word():
    assert make_stack_id("", []) == "stack"
    assert make_target_id("", []) == "target"


def test_cut_to_32_characters():
    out = make_stack_id("a" * 50, [])
    assert out == "a" * 32
    validate_handle(out)


def test_a_suffix_after_the_cap_stays_within_32():
    base = "b" * 40
    first = make_stack_id(base, [])
    second = make_stack_id(base, [first])
    assert len(second) <= 32 and second.endswith("-2")
    validate_handle(second, taken=[first])
    taken = [first] + [make_stack_id(base, [first])]
    # many collisions: a two-digit suffix still fits
    for _ in range(12):
        taken.append(make_stack_id(base, taken))
    assert all(len(t) <= 32 for t in taken)
    assert len({t.casefold() for t in taken}) == len(taken)
    assert taken[-1].endswith("-14")


def test_collisions_are_case_folded():
    assert make_stack_id("Cells", ["cells"]) == "Cells-2"
    assert make_stack_id("a b", ["a_b"]) == "a_b-2"


@pytest.mark.parametrize("stem,expected", [("con", "con_stack"), ("COM1", "COM1_stack"),
                                           ("trash", "trash_stack"), ("Geometry", "Geometry_stack")])
def test_a_reserved_result_gets_a_word_appended(stem, expected):
    assert make_stack_id(stem, []) == expected
    validate_handle(expected)


def test_target_reserved_word_gets_target_appended():
    assert make_target_id("tables", []) == "tables_target"
    assert make_target_id("cells", ["cells"]) == "cells-2"


def test_every_made_id_passes_validation_against_what_was_taken():
    taken: list = []
    for stem in ["a b", "a_b", "A_B", "con", "_x", "", "z" * 40, "z" * 40, "é"]:
        new = make_stack_id(stem, taken)
        validate_handle(new, taken=taken)
        taken.append(new)


# -- the path budget ---------------------------------------------------------

def test_path_budget_refuses_a_long_workspace_without_long_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(ids, "long_paths_enabled", lambda: False)
    deep = tmp_path / ("d" * 120)
    with pytest.raises(PathBudgetError) as err:
        check_path_budget(deep)
    assert str(deep) in str(err.value)


def test_path_budget_passes_a_short_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(ids, "long_paths_enabled", lambda: False)
    monkeypatch.setattr(ids, "WINDOWS_PATH_LIMIT", 10_000)
    check_path_budget(tmp_path)


def test_path_budget_passes_any_length_when_long_paths_are_on(tmp_path, monkeypatch):
    monkeypatch.setattr(ids, "long_paths_enabled", lambda: True)
    check_path_budget(tmp_path / ("d" * 300))


@pytest.mark.skipif(sys.platform != "win32", reason="a C:\\ workspace path is absolute only on Windows")
@pytest.mark.parametrize("length", [74, 107])
def test_a_desktop_and_a_onedrive_desktop_workspace_both_fit(monkeypatch, length):
    monkeypatch.setattr(ids, "long_paths_enabled", lambda: False)
    ws = "C:\\" + "w" * (length - 3)
    assert len(ws) == length
    n = check_path_budget(ws, "s_patch_0001", "cells")
    assert n <= ids.WINDOWS_PATH_LIMIT


@pytest.mark.skipif(sys.platform != "win32", reason="a C:\\ workspace path is absolute only on Windows")
def test_the_budget_counts_the_real_handles_and_refuses_only_the_live_tree(monkeypatch):
    monkeypatch.setattr(ids, "long_paths_enabled", lambda: False)
    ws = "C:\\" + "w" * 71                                   # 74 characters
    check_path_budget(ws, "s" * 32, "t" * 32)               # 74 + 185 = 259: the limit itself fits
    with pytest.raises(PathBudgetError):
        check_path_budget(ws + "w", "s" * 32, "t" * 32)
    assert ids.live_path_length(ws, "s1", "cells") == 74 + len("/regions/") + 2 + 1 + 5 + 1 + ids.LIVE_TREE_EXTRA


@pytest.mark.skipif(sys.platform != "win32", reason="a C:\\ workspace path is absolute only on Windows")
def test_a_path_only_the_trash_overflows_is_a_warning(monkeypatch, caplog):
    monkeypatch.setattr(ids, "long_paths_enabled", lambda: False)
    ws = "C:\\" + "w" * 100
    with caplog.at_level("WARNING", logger="packages.epicycle_io.regions_ids"):
        check_path_budget(ws, "s" * 20, "cells")
    assert any("long-path" in r.getMessage() for r in caplog.records)


@pytest.mark.skipif(sys.platform != "win32", reason="the long-path form is Windows-only")
def test_long_paths_take_the_long_path_prefix():
    from packages.epicycle_io.regions_files import long_path

    short = "C:\\a\\b"
    assert long_path(short) == short
    deep = "C:\\" + "x" * 300
    assert long_path(deep) == "\\\\?\\" + deep
    assert long_path("\\\\server\\share\\" + "y" * 300).startswith("\\\\?\\UNC\\server\\share\\")
