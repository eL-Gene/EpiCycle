"""Step 4's segmentations: the words and counts the panel shows for them.

Qt-free.  A *segmentation* (file term: target) is what is segmented in the
stacks (a name, a kind word, the model and settings that find it) with one
result per stack.  The stacks, their ticks and voxel sizes are shared; the
state manager keeps each stack's result per segmentation.  Nothing here
hard-codes a kind: the kind is a free word, shown as it is.
"""
from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

from . import _step4_text as T

#: The statuses that hold 3D cells, and those measured.
RECONSTRUCTED_OR_LATER = frozenset({"reconstructed", "qc_extracted",
                                    "finalized"})
MEASURED_OR_LATER = frozenset({"qc_extracted", "finalized"})

#: The segmentation every workspace starts with.  Step 4's own per-stack
#: files from before segmentations existed (the Workbench cache, the removed
#: border cells, the exported meshes) belong to it, under their old names.
FIRST_TARGET = "cells"
KEY_JOIN = "__"


def file_word(name: str, fallback: str = FIRST_TARGET) -> str:
    """A segmentation's display name as a file-name word: spaces become
    ``_``, anything but letters, digits, ``_`` and ``-`` is dropped
    (*fallback* when nothing is left)."""
    import re
    word = re.sub(r"\s+", "_", str(name or "").strip())
    word = re.sub(r"[^A-Za-z0-9_-]", "", word)
    return word or str(fallback or FIRST_TARGET)


def keyed_name(name: str, target: Optional[str]) -> str:
    """The one rule for a per-stack file or folder Step 4 keeps outside the
    region store: the first segmentation (``cells``) keeps the old *name*,
    every other segmentation gets ``{name}__{target}`` beside it -- a
    sibling, never inside the first one's folder, so deleting one never
    reaches the other."""
    t = str(target or FIRST_TARGET)
    return str(name) if t == FIRST_TARGET else f"{name}{KEY_JOIN}{t}"


def _units(n: int) -> str:
    from ..ui_shell.theme import pipe_units
    return pipe_units("stack", n)


def counts(statuses: Iterable[str]) -> Tuple[int, int, int]:
    """``(k, n, m)``: stacks with 3D cells, stacks listed, stacks measured."""
    sts = [str(s or "unprocessed") for s in statuses]
    k = sum(1 for s in sts if s in RECONSTRUCTED_OR_LATER)
    m = sum(1 for s in sts if s in MEASURED_OR_LATER)
    return k, len(sts), m


def statuses_of(state_manager, names: Sequence[str], target: str
                ) -> List[str]:
    """The status of each listed stack's result for *target*."""
    return [state_manager.result_status(n, target) for n in names]


def row_line2(k: int, n: int, m: int) -> str:
    return T.TARGET_ROW_LINE2.format(k=k, n=n, units=_units(n), m=m)


def combo_item(name: str, k: int, n: int, *, active: bool) -> str:
    """One item of the Segmentation rows' combos; the active one is marked
    with the list's dot (as the run row's "● Default" was)."""
    text = T.TARGET_ITEM.format(target=name, k=k, n=n, units=_units(n))
    return f"{T.TARGET_ACTIVE_DOT} {text}" if active else text


def row_targets_line(parts: Sequence[Tuple[str, str]]) -> str:
    """A wide row's segmentations line from ``(name, status)`` parts;
    empty with fewer than two segmentations (one segmentation: the rows
    look as they always did)."""
    if len(parts) < 2:
        return ""
    from ..ui_shell.theme import STACK_STATUS_DOTS
    out = []
    for name, status in parts:
        dots = STACK_STATUS_DOTS.get(str(status or ""), "") or "○"
        out.append(T.ROW_TARGET_PART.format(target=name, dots=dots))
    return T.ROW_TARGET_JOIN.join(out)


def model_desc(kind: Optional[str]) -> str:
    """The Model block's line for the active segmentation's kind."""
    return T.SEG_MODEL_DESC_KIND.format(kind=str(kind or "cells"))


def name_problem(state_manager, name: str, *, but: Optional[str] = None
                 ) -> str:
    """Why *name* cannot name a segmentation ("" when it can)."""
    name = str(name or "").strip()
    if not name:
        return T.NEW_TARGET_NAME_EMPTY
    if state_manager.name_taken(name, but=but):
        return T.NEW_TARGET_NAME_TAKEN.format(target=name)
    return ""
