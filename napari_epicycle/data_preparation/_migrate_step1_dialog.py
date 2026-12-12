"""Themed Qt dialog for the Step 1 layout-migration auto-prompt.

Sibling to ``_migrate_step1_layout.py`` (which owns the pure logic). This
module owns the user-facing prompt + execute trigger, mirroring the Step 2
``_migrate_split_to_flat_dialog.py`` pattern.

Auto-prompt flow (called from the controller's workspace-load hook):

    workspace set → should_offer_migration? → prompt
        Skip This Session / Don't Ask Again / Migrate Now
                              │               │
                       mark_migration_skipped  execute_migration
                                               (backup + auto-rollback)
                                                     → result dialog

The prompt and the result notice wear the settings-dialog family in the
caller's *accent* (Step 1 passes its blue; the default is amber).

The underlying migration logic + the ``should_offer_migration`` decision are
unit-tested in ``tests/data_preparation/test_migrate.py``; the windows' look
in ``tests/data_preparation/test_step1_windows_family_look.py``.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Optional, Tuple

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QDialog,
    QLabel,
    QWidget,
)

from ..ui_shell.theme import (
    PANEL_HELP_STYLE,
    _DIALOG_BTN_CANCEL,
    dialog_confirm_btn_style,
    themed_notice,
)
from . import _dialog_frame as frame
from . import _migrate_step1_layout as mlogic


class UserChoice(str, Enum):
    MIGRATE = "migrate"
    SKIP_SESSION = "skip_session"
    SKIP_FOREVER = "skip_forever"


def prompt_and_migrate_if_needed(
    parent: Optional[QWidget], workspace, *, accent: str = "amber",
) -> Tuple[UserChoice, Optional[mlogic.ExecutionResult]]:
    """Plan → prompt → execute if the user agrees. Returns (choice, result).

    Side effects: persists the skip marker on SKIP_FOREVER; on MIGRATE runs
    ``execute_migration`` (which backs up + auto-rolls-back) and shows a
    success/failure notice.  *accent* (a family accent name or ``#rrggbb``)
    colours the prompt and the notice.
    """
    workspace = Path(workspace)
    try:
        plan = mlogic.plan_migration(workspace)
    except Exception as e:
        print(f"[STEP1-MIGRATE] plan_migration raised ({type(e).__name__}: {e}); skipping")
        return UserChoice.SKIP_SESSION, None

    if plan.is_empty or mlogic.is_migration_skipped(workspace):
        return UserChoice.SKIP_SESSION, None

    choice = _prompt_migration(parent, plan, accent=accent)
    print(f"[STEP1-MIGRATE] user choice = {choice.value}")

    if choice == UserChoice.SKIP_SESSION:
        return choice, None

    if choice == UserChoice.SKIP_FOREVER:
        try:
            mlogic.mark_migration_skipped(workspace)
        except OSError as e:
            print(f"[STEP1-MIGRATE] failed to persist skip marker: {e}")
        return choice, None

    # MIGRATE — execute_migration handles backup + auto-rollback internally.
    try:
        result = mlogic.execute_migration(plan)
    except Exception as e:
        _show_result_dialog(parent, success=False,
                            error=f"{type(e).__name__}: {e}", accent=accent)
        return choice, None
    _show_result_dialog(parent, success=True, result=result, accent=accent)
    return choice, result


def _prompt_migration(parent, plan: mlogic.MigrationPlan, *,
                      accent: str = "amber") -> UserChoice:
    dlg = _MigrationPromptDialog(parent, plan, accent=accent)
    dlg.exec_()
    choice = dlg.choice
    dlg.deleteLater()            # answered: read its choice, then let it go
    return choice


class _MigrationPromptDialog(QDialog):
    """Themed 3-choice prompt: Skip This Session / Don't Ask Again / Migrate Now."""

    def __init__(self, parent: Optional[QWidget], plan: mlogic.MigrationPlan,
                 *, accent: str = "amber"):
        super().__init__(parent)
        self.plan = plan
        self.choice: UserChoice = UserChoice.SKIP_SESSION  # default if X'd
        self.setWindowTitle("Step 1 Layout Migration Available")
        self.setMinimumWidth(640)
        self.setModal(True)
        self.setStyleSheet(frame.dialog_sheet(accent))

        self._frame = frame.build_frame(self, self.windowTitle())
        body = self._frame.body
        layout = self._frame.body_layout

        header = QLabel("This workspace can be tidied into the new layout.",
                        parent=body)
        header.setWordWrap(True)
        layout.addWidget(header)

        n = len(plan.patches)
        body_lines = [
            f"<p>Found <b>{n}</b> extracted patch(es) stored loosely at the "
            "workspace root.</p>",
            "<p>Migration will:</p>",
            "<ul>",
            "<li>Move each patch (TIFF + <code>_metadata.json</code>) into "
            "<code>artifacts/step1/patches/</code></li>",
            "<li>Build the <code>step1_state.json</code> registry from the sidecars</li>",
            "<li>Create a full backup first + auto-rollback if anything fails</li>",
            "</ul>",
        ]
        if plan.conflicts:
            body_lines.append(
                f"<p><i>{len(plan.conflicts)} item(s) will be skipped "
                "(name conflict or ambiguous) and left where they are.</i></p>"
            )
        text = QLabel("".join(body_lines), parent=body)
        text.setWordWrap(True)
        text.setTextFormat(Qt.RichText)
        layout.addWidget(text)

        footer = QLabel(
            "<i>This is optional — Steps 2 and 3 can still browse to your patches "
            "either way. Migrating once cleans up the workspace permanently.</i>",
            parent=body,
        )
        footer.setWordWrap(True)
        footer.setStyleSheet(PANEL_HELP_STYLE)
        layout.addWidget(footer)
        layout.addStretch(1)

        foot = self._frame.foot
        confirm_style = dialog_confirm_btn_style(accent)

        b_skip = frame.foot_button(self, "Skip This Session", _DIALOG_BTN_CANCEL)
        b_skip.clicked.connect(lambda: self._choose(UserChoice.SKIP_SESSION))
        foot.addWidget(b_skip)

        b_never = frame.foot_button(self, "Don't Ask Again", _DIALOG_BTN_CANCEL)
        b_never.clicked.connect(lambda: self._choose(UserChoice.SKIP_FOREVER))
        foot.addWidget(b_never)

        b_migrate = frame.foot_button(self, "Migrate Now", confirm_style)
        b_migrate.clicked.connect(lambda: self._choose(UserChoice.MIGRATE))
        foot.addWidget(b_migrate)
        self.skip_button, self.never_button, self.migrate_button = (
            b_skip, b_never, b_migrate)

        frame.fit_to_screen(self, self._frame)

    def _choose(self, choice: UserChoice) -> None:
        self.choice = choice
        self.accept()


def _show_result_dialog(
    parent: Optional[QWidget], *, success: bool,
    result: Optional[mlogic.ExecutionResult] = None, error: Optional[str] = None,
    accent: str = "amber",
) -> None:
    """The family notice saying how the migration went (same words as the
    message box it replaced; the words carry success or failure)."""
    if success:
        title = "Step 1 Migration — Complete"
        moved = result.moved if result else 0
        msg = (
            f"Migration complete.\n\n"
            f"Moved {moved} patch(es) into artifacts/step1/patches/."
        )
        skipped = (result.conflicts + result.skipped) if result else []
        if skipped:
            msg += (
                f"\n\n{len(skipped)} item(s) were skipped (conflict/ambiguous) "
                "and left at the workspace root for you to resolve manually."
            )
        if result and result.backup_dir:
            msg += f"\n\nA backup was kept at:\n  {result.backup_dir}"
    else:
        title = "Step 1 Migration — Failed"
        msg = (
            f"Migration failed and was automatically rolled back.\n\n"
            f"Error: {error or 'unknown'}\n\n"
            f"Your patches are unchanged at the workspace root."
        )
    themed_notice(parent, title, msg, accent=accent)
