"""The workspace lock's process check reads a live process as alive and an
ended one as dead, on Windows too (where ``os.kill(pid, 0)`` does not probe:
it sends a console event)."""
from __future__ import annotations

import os
import subprocess
import sys

from packages.epicycle_io.state_store import WorkspaceLock, _pid_alive


def test_this_process_is_alive():
    assert _pid_alive(os.getpid())


def test_a_live_process_in_another_console_is_alive():
    flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
    child = subprocess.Popen([sys.executable, "-c",
                              "import time; time.sleep(60)"],
                             creationflags=flags)
    try:
        assert _pid_alive(child.pid)
    finally:
        child.kill()
        child.wait()


def test_an_ended_process_is_dead():
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    assert not _pid_alive(child.pid)


def test_a_lock_left_by_an_ended_process_is_taken_over(tmp_path):
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    (tmp_path / "workspace.lock").write_text(str(child.pid), encoding="utf-8")
    lock = WorkspaceLock(str(tmp_path))
    assert lock.acquire()
    lock.release()


def test_a_lock_held_by_a_live_process_is_refused(tmp_path):
    child = subprocess.Popen([sys.executable, "-c",
                              "import time; time.sleep(60)"])
    try:
        (tmp_path / "workspace.lock").write_text(str(child.pid),
                                                 encoding="utf-8")
        assert not WorkspaceLock(str(tmp_path)).acquire()
    finally:
        child.kill()
        child.wait()
