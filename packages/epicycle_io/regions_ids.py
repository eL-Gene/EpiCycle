"""Handles of the region folder: stack ids, target names, and the Windows path budget.

A handle names a folder under ``{workspace}/regions/``: the stack id (``regions/{stack_id}/``) and the
target (``regions/{stack_id}/{target}/``).  The rules, in plain words:

* one ASCII letter or digit, then up to 31 ASCII letters, digits, ``_`` or ``-`` (32 characters at
  most, Step 3's run-handle rule cut to 32 for the Windows path budget);
* unique ignoring case within its parent folder (Windows folders ignore case);
* never a folder word the region layout itself uses (``geometry``, ``pairings``, ``tables``,
  ``trash``, ``regions``) and never a Windows device name (``CON``, ``PRN``, ``AUX``, ``NUL``,
  ``COM1``-``COM9``, ``LPT1``-``LPT9``), in any case.

A stack id is assigned once, when a stack is first listed, and never changes; the user renames the
display name only.  ``make_stack_id`` is the one function that proposes it, from the input's file
stem.  The default follows the reviewed recommendation:

* every character outside ``A-Z a-z 0-9 _ -`` becomes ``_`` (so ``a b`` and ``a_b`` both give
  ``a_b``, and the second gets a suffix);
* a first character that is not a letter or digit gets a one-letter prefix (``s`` for a stack,
  ``t`` for a target): ``_merged`` gives ``s_merged``;
* the result is cut to 32 characters;
* a reserved result gets a word appended (``con`` gives ``con_stack``, ``tables`` as a target gives
  ``tables_target``);
* on a collision (ignoring case) ``-2``, ``-3``, ... is appended, the base cut first so the whole id
  stays within 32 characters (``-2`` leaves 30 characters of base, ``-10`` leaves 29).

Callers persist the id at the first write and never recompute it (a second listing order could
otherwise give two stacks each other's ids).

The path budget: before the first write a writer checks the longest path the LIVE tree will hold
(the workspace path, ``/regions/``, the actual stack id and target, then about 110 characters for the
temp file of a level-0 zarr chunk) against Windows' limit of 259 characters, and refuses with a
sentence naming the folder only when that does not fit and long paths are not enabled.  The trash
copies are longer still; they are moved and emptied through Windows' long-path form, so a
path that only the trash would overflow is a warning, not a refusal.  A plain Desktop workspace
(about 74 characters) and a OneDrive Desktop (about 107) both fit.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path
from typing import Iterable

from .regions_files import RegionsError

logger = logging.getLogger(__name__)

HANDLE_MAX = 32
HANDLE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
_OUTSIDE = re.compile(r"[^A-Za-z0-9_-]")

#: folder words of the layout, then the Windows device names (all case-folded)
RESERVED = frozenset(
    {"geometry", "pairings", "tables", "trash", "regions", "con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)

#: the characters a target folder's deepest live file adds (the temp file of a level-0 zarr chunk)
LIVE_TREE_EXTRA = 110
#: what the trash adds on top of the live tree (``/.trash/``, then ``-gen{n}-{stamp}`` after the target)
TRASH_EXTRA = len("/.trash/") + len("-gen999999-") + 22
_WARNED: set = set()
#: the longest path Windows allows without long paths (260 with the terminating NUL)
WINDOWS_PATH_LIMIT = 259


class InvalidHandleError(RegionsError, ValueError):
    """A stack id, target or pairing id that breaks the handle rules."""


class PathBudgetError(RegionsError):
    """The workspace path is too long for the region folders on this Windows install."""


def is_reserved(name: str) -> bool:
    """True for a layout folder word or a Windows device name, in any case."""
    return str(name).casefold() in RESERVED


def validate_handle(handle: str, *, taken: Iterable[str] = (), what: str = "id") -> str:
    """Return ``handle`` when it is a valid, free handle; raise :class:`InvalidHandleError` otherwise.

    ``taken`` holds the handles already used in the same parent folder; the comparison ignores case.
    """
    if not isinstance(handle, str) or not HANDLE_PATTERN.match(handle):
        raise InvalidHandleError(
            f"The {what} {handle!r} must start with a letter or digit and hold at most "
            f"{HANDLE_MAX} letters, digits, '_' or '-'."
        )
    if is_reserved(handle):
        raise InvalidHandleError(f"The {what} {handle!r} is a reserved name; choose another.")
    folded = {str(t).casefold() for t in taken}
    if handle.casefold() in folded:
        raise InvalidHandleError(f"The {what} {handle!r} is already used here (names ignore case).")
    return handle


def _base(name: str, *, prefix: str, empty: str, reserved_suffix: str) -> str:
    s = _OUTSIDE.sub("_", str(name or ""))
    if not s:
        s = empty
    if not s[0].isalnum():
        s = prefix + s
    s = s[:HANDLE_MAX]
    if is_reserved(s):
        s = s[: HANDLE_MAX - len(reserved_suffix)] + reserved_suffix
    return s


def make_handle(name: str, taken: Iterable[str], *, prefix: str, empty: str, reserved_suffix: str) -> str:
    """The default handle for ``name`` that is free in ``taken`` (see the module rules)."""
    folded = {str(t).casefold() for t in taken}
    base = _base(name, prefix=prefix, empty=empty, reserved_suffix=reserved_suffix)
    if base.casefold() not in folded:
        return base
    n = 2
    while True:
        suffix = f"-{n}"
        cand = base[: HANDLE_MAX - len(suffix)] + suffix
        if cand.casefold() not in folded and not is_reserved(cand):
            return cand
        n += 1


def make_stack_id(name: str, taken: Iterable[str]) -> str:
    """The default stack id for a file stem ``name`` (pass the stem, not the file name)."""
    return make_handle(name, taken, prefix="s", empty="stack", reserved_suffix="_stack")


def make_target_id(kind: str, taken: Iterable[str]) -> str:
    """The default target name for a result ``kind`` (``cells``, ``nuclei``)."""
    return make_handle(kind, taken, prefix="t", empty="target", reserved_suffix="_target")


def long_paths_enabled() -> bool:
    """True when Windows long paths are on (always True off Windows)."""
    if sys.platform != "win32":
        return True
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as key:
            value, _ = winreg.QueryValueEx(key, "LongPathsEnabled")
        return bool(value)
    except OSError:
        return False


def live_path_length(workspace: "str | os.PathLike", stack_id: str = None, target: str = None) -> int:
    """The length of the deepest live path of one target folder (a handle not given counts 32)."""
    ws = str(Path(workspace).absolute())
    stack = HANDLE_MAX if stack_id is None else len(stack_id)
    tgt = HANDLE_MAX if target is None else len(target)
    return len(ws) + len("/regions/") + stack + 1 + tgt + 1 + LIVE_TREE_EXTRA


def check_path_budget(workspace: "str | os.PathLike", stack_id: str = None, target: str = None) -> int:
    """Refuse a target folder whose live files would pass Windows' path limit; return that length.

    Only the live tree is held to the limit; a trash path over it is logged as a warning (the trash
    is moved and emptied through the long-path form).  With long paths on nothing is refused."""
    longest = live_path_length(workspace, stack_id, target)
    if longest > WINDOWS_PATH_LIMIT and not long_paths_enabled():
        ws = str(Path(workspace).absolute())
        raise PathBudgetError(
            f"The workspace folder {ws} is too deep for the result folders (their files would need "
            f"{longest} characters; Windows allows {WINDOWS_PATH_LIMIT}).  Move the workspace to a "
            "shorter path, or turn on Windows long paths."
        )
    key = (str(workspace), stack_id, target)
    if longest + TRASH_EXTRA > WINDOWS_PATH_LIMIT and key not in _WARNED and not long_paths_enabled():
        _WARNED.add(key)
        logger.warning("Deleted results of %s will sit at paths of about %d characters; they are moved "
                       "through the long-path form.", workspace, longest + TRASH_EXTRA)
    return longest
