"""Step 4's reads and writes of a stack's region folder, on the panel.

The controller mixes this in.  Every write of a stack whose result is in
``regions/`` goes through the region store on a worker thread: Save writes
the labels (``write_labels``, all or nothing with the table the store keeps
for them), then a Measure held for them; Reset writes the original back.
The marks are not Save's: they are written as they are made
(``_step4_marks.py``).  A Save that gives new cells new ids (an id at or
under the result's floor, e.g. painted with the id of a removed cell) tells
the log, and those cells start unmarked.  The synchronous callers wait in
a local event loop, so a Save still answers True / False and the close-time
Save is awaited.  The ① counts are read from the region on a worker too.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from qtpy.QtCore import QEventLoop, QObject, QThread, Signal

from . import _step4_region as R
from . import _step4_text as S4T


class StaleSave(RuntimeError):
    """The labels on disk changed since they were loaded: nothing written."""


class PartialSave(RuntimeError):
    """Part of a Save was written (the labels) and the rest (the held
    table) was not."""


class _RegionWriteWorker(QObject):
    """One region write: the labels (when given), then the held Measure.
    Never touches a widget."""

    finished = Signal(object)

    def __init__(self, workspace: str, record: dict, *, volume=None,
                 reason: Any = "edit", write_id: Optional[str] = None,
                 high_water: Optional[int] = None, renumber: bool = True,
                 measure: Optional[dict] = None) -> None:
        super().__init__()
        self._ws, self._record = workspace, record
        self._volume, self._reason = volume, reason
        self._wid, self._hw, self._renumber = write_id, high_water, renumber
        self._measure = measure

    def run(self) -> None:
        from packages.epicycle_io.regions import StaleLabelsError
        out: Dict[str, Any] = {"ok": False}
        try:
            store = R.open_store(self._ws, self._record)
            if store is None:
                raise RuntimeError("the stack's results folder is gone")
            wid = self._wid
            id_map: Dict[int, int] = {}
            if self._volume is not None:
                lw = store.write_labels(
                    self._volume, reason=self._reason, labels_write_id=wid,
                    high_water=self._hw, renumber_reused=self._renumber)
                if lw is not None:
                    wid, id_map = lw.write_id, dict(lw.id_map or {})
                    # known at once: a later step that fails still names
                    # the labels now on disk
                    out["write_id"], out["id_map"] = wid, id_map
                    out["removal_only"] = bool(getattr(lw, "removal_only",
                                                       False))
                    out["measure_current"] = bool(getattr(
                        lw, "measure_current", False))
                    out["warnings"] = list(lw.warnings or [])
                    out["next_id"] = int(store.next_label_id())
                    # the ids now on disk (the store's renumbering applied)
                    ids = np.unique(self._volume)
                    ids = ids[ids > 0].astype(np.int64)
                    if id_map:
                        ids = np.unique(np.array(
                            [id_map.get(int(v), int(v)) for v in ids],
                            dtype=np.int64))
                    out["ids"] = ids
                out["labels_written"] = lw is not None
            else:
                run = store.run()
                if wid and run.labels_write_id != wid:
                    raise StaleLabelsError("the labels changed on disk")
            out["write_id"], out["id_map"] = wid, id_map
            if self._measure is not None:
                m = self._measure
                df, labels = m["df"], m["labels"]
                if id_map:
                    df = df.copy()
                    df["label"] = [id_map.get(int(v), int(v))
                                   for v in df["label"]]
                    labels = remap(labels.copy(), id_map)
                    edges = m.get("edges")
                    if edges is not None:
                        edges = edges.copy()
                        for c in ("label_a", "label_b"):
                            edges[c] = [id_map.get(int(v), int(v))
                                        for v in edges[c]]
                    m = dict(m, edges=edges)
                mw = R.write_step4_measure(
                    store, df, labels, labels_write_id=wid,
                    spacing=m.get("spacing"),
                    z_orientation=m.get("z_orientation"),
                    edges=m.get("edges"))
                out["table_write_id"] = mw.write_id
                out["measured_rows"] = int(mw.n_rows)
            out["ok"] = True
        except StaleLabelsError as exc:
            out.update(ok=False, stale=True, error=str(exc))
        except BaseException as exc:      # noqa: BLE001
            import traceback
            traceback.print_exc()
            out.update(ok=False, error=f"{type(exc).__name__}: {exc}")
        self.finished.emit(out)


class _Waiter(QObject):
    """Holds the worker's answer and ends the local loop (a bound slot)."""

    def __init__(self, loop: QEventLoop) -> None:
        super().__init__()
        self._loop = loop
        self.result: Dict[str, Any] = {}

    def take(self, result) -> None:
        self.result = dict(result or {})
        self._loop.quit()


def remap(volume: np.ndarray, id_map: Dict[int, int]) -> np.ndarray:
    """Apply a store's ``id_map`` (old -> new) to *volume* in place."""
    if not id_map:
        return volume
    olds = np.fromiter((int(k) for k in id_map), dtype=np.int64)
    news = np.fromiter((int(v) for v in id_map.values()), dtype=np.int64)
    mask = np.isin(volume, olds)
    if mask.any():
        vals = volume[mask].astype(np.int64)
        order = np.argsort(olds)
        idx = np.searchsorted(olds[order], vals)
        volume[mask] = news[order][idx].astype(volume.dtype)
    return volume


#: How long the thread of a finished write is waited for (ms).
_THREAD_WAIT_MS = 10000
#: A write's thread that did not stop in time: kept referenced, never
#: destroyed while it runs.
_PARKED_THREADS: set = set()


def run_and_wait(worker: QObject) -> Dict[str, Any]:
    """Run *worker* on its own thread; wait in a local event loop (the
    panel stays painted); return its answer.  The thread is told to quit
    from here (not only by a queued call the loop may never deliver), and
    the wait for it has a limit."""
    loop = QEventLoop()
    waiter = _Waiter(loop)
    thread = QThread()
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.finished.connect(waiter.take)
    worker.finished.connect(thread.quit)
    thread.start()
    if not waiter.result:
        loop.exec_() if hasattr(loop, "exec_") else loop.exec()
    thread.quit()
    if not thread.wait(_THREAD_WAIT_MS):
        print(f"[STEP4-SAVE] the write's thread did not stop within "
              f"{_THREAD_WAIT_MS // 1000} s; kept until it does")
        _PARKED_THREADS.add((thread, worker))
    return waiter.result


class _RegionCountsWorker(QObject):
    """The ① counts of stacks in ``regions/``: per stack, its table's rows
    bucketed by the saved marks."""

    counted = Signal(object, object)          # stamp, {name: counts}

    def __init__(self, workspace: str, requests, stamp) -> None:
        super().__init__()
        self._ws, self._requests, self._stamp = workspace, requests, stamp

    def run(self) -> None:
        from napari_epicycle.fusion_reconstruction.qc_plot_widget import (
            WB_TIER_BUCKETS, wb_tier_bucket,
        )
        from napari_epicycle.fusion_reconstruction._step3_tier_counts import (
            tier_counts_from_csv,
        )
        out = {}
        for name, record in self._requests:
            if isinstance(record, str):
                out[name] = tier_counts_from_csv(
                    record, order=WB_TIER_BUCKETS, bucket_of=wb_tier_bucket)
                continue
            try:
                store = R.open_store(self._ws, record)
                table = (store.read_table() if store is not None and
                         R.measure_current(store.run().raw) else None)
                if table is None:
                    out[name] = None
                    continue
                marks = R.saved_marks(store, self._ws)
                counts = {w: 0 for w in WB_TIER_BUCKETS}
                for lab in table["label"]:
                    word = wb_tier_bucket(marks.get(int(lab)) or None)
                    if word in counts:
                        counts[word] += 1
                out[name] = counts
            except Exception as exc:      # noqa: BLE001 -- a decoration
                print(f"[STEP4-UI] counts of {name}: {exc}")
                out[name] = None
        self.counted.emit(self._stamp, out)


def _alive(thread) -> bool:
    try:
        return thread.isRunning()
    except RuntimeError:
        return False


class RegionIOMixin:
    """The controller's region reads and writes."""

    def _region_store(self, record):
        return R.open_store(self.working_dir, record)

    def _is_region(self, record) -> bool:
        return R.region_of(record) is not None

    def _note_edit(self, kind: str) -> None:
        """What changed the in-memory labels since the last Save (the labels
        write's reason)."""
        kinds = getattr(self, "_edit_kinds", None)
        if kinds is None:
            kinds = self._edit_kinds = set()
        kinds.add(kind)

    def _write_region_files(self, stack_name, record, tag):
        """Save of a stack in ``regions/``: the labels (when edited) and the
        Measure held for them (never the marks: they are on disk already);
        on a worker, waited for.  Applies
        the store's renumbering to the volume, the layer and the table
        before returning.  Raises on a failure: nothing written when the
        labels were refused; when the labels were written and the table
        was not, the volume follows the labels on disk and the
        stack stays unsaved, so the next Save writes the rest.  (The store
        writes labels and table in two calls, so this is the nearest to all
        or nothing it allows.)"""
        # the marks are not Save's, but every change waiting for its second
        # is written first (one writer of the folder at a time)
        flush = getattr(self, "_flush_marks_now", None)
        if callable(flush):
            flush("Save")
        # The worker reads copies: the wait below runs a local event loop,
        # and nothing the panel does meanwhile may change what is written.
        dirty = bool(getattr(self, "_labels_dirty", False))
        vol = self._labels_volume.copy() if dirty and \
            self._labels_volume is not None else None
        held = getattr(self, "_held_measure", None)
        if held is not None and held.get("epoch") != self._labels_epoch:
            print(f"[STEP4-SAVE] {stack_name}: the held Measure is out of "
                  f"date (edited since); not written")
            held = None
            self._held_measure = None
        measure = None
        if held is not None:
            measure = dict(held, df=held["df"].copy(),
                           labels=vol if vol is not None
                           else self._labels_volume.copy())
        kinds = sorted(getattr(self, "_edit_kinds", None) or ()) or ["edit"]
        reason = kinds[0] if len(kinds) == 1 else kinds
        hw = None
        if vol is not None and vol.size:
            hw = int(max(int(vol.max()),
                         int(getattr(self, "_session_high_water", 0) or 0)))
        worker = _RegionWriteWorker(
            str(self.working_dir), record, volume=vol, reason=reason,
            write_id=getattr(self, "_loaded_write_id", None), high_water=hw,
            renumber=True, measure=measure)
        res = run_and_wait(worker)
        wrote = bool(res.get("labels_written")) or "table_write_id" in res
        fields = (measure or {}).get("fields")
        if "table_write_id" in res and fields:
            # the held Measure's table is on disk: the record says so now
            self.state_manager.set_stack_status(stack_name, "qc_extracted",
                                                **fields)
            self.state_manager.clear_stack_keys(
                stack_name, ["finalized_at", "finalized_fingerprint"])
        if res.get("stale") and not wrote:
            raise StaleSave(res.get("error") or "stale")
        if not res.get("ok"):
            if res.get("write_id"):
                # the labels were written, the table was not:
                # the volume follows the labels on disk, the edit stays
                # unsaved so the next Save writes the rest
                self._follow_written_labels(stack_name, res, tag)
            why = res.get("error") or "the region write failed"
            raise PartialSave(why) if wrote else RuntimeError(why)
        self._follow_written_labels(stack_name, res, tag)
        self._edit_kinds = set()
        if measure is not None:
            self._held_measure = None
        self._last_write = {"labels": True, "csv": True}
        parts = []
        if res.get("labels_written"):
            parts.append("labels")
        if "table_write_id" in res:
            parts.append(f"table ({res.get('measured_rows', 0)} cells)")
        self.ui.log_output.append(
            f"[{tag}] written into regions/{R.region_of(record)[0]}")
        return parts

    def _follow_written_labels(self, stack_name, res, tag) -> None:
        """The loaded volume, the layer and the table follow a labels write
        (its renumbering; its write id for the next Save).  A renumbered
        cell is a new cell: the mark its old id has in the marks file
        belongs to the removed cell that had that id, never to it; a mark
        made on it since the last Save (kept in Step 4) follows it to its
        new id and is written now.  The mark Undo history and the selection
        follow the new ids."""
        df = self._qc_features_df
        id_map = {int(k): int(v) for k, v in (res.get("id_map") or {}).items()}
        if id_map:
            remap(self._labels_volume, id_map)
            if df is not None:
                df["label"] = [id_map.get(int(v), int(v))
                               for v in df["label"]]
                if "qc_tier" in df.columns:
                    df.loc[df["label"].isin(list(id_map.values())),
                           "qc_tier"] = ""
            history = getattr(self, "_mark_history", None) or []
            self._mark_history = [
                ([id_map.get(int(v), int(v)) for v in labels], before)
                for labels, before in history]
            for attr in ("_selected_label_ids", "_isolated_label_ids"):
                sel = getattr(self, attr, None)
                if sel:
                    setattr(self, attr, type(sel)(id_map.get(int(v), int(v))
                                         for v in sel))
            lyr = self._find_labels_layer()
            if lyr is not None:
                lyr.data = self._labels_volume
                lyr.refresh()
            self.ui.log_output.append(
                f"[{tag}] " + S4T.say(S4T.LOG_IDS_RENUMBERED,
                                      n=len(id_map), stack=stack_name))
        follow = getattr(self, "_marks_follow_labels_write", None)
        if callable(follow):
            follow(id_map, res.get("ids"))
        if res.get("next_id"):
            self._next_label_id = int(res["next_id"])
        if id_map:
            # the brush was on an id this result had used: move it above
            self._set_selected_label()
        if res.get("write_id"):
            self._loaded_write_id = res.get("write_id")
        held = getattr(self, "_held_measure", None)
        if id_map and held is not None:
            # a held table names the old ids: renumber it with the volume
            hdf = held["df"].copy()
            hdf["label"] = [id_map.get(int(v), int(v)) for v in hdf["label"]]
            held["df"] = hdf

    def _set_selected_label(self) -> None:
        """The labels layer's paint id: the next id above every id this
        result ever used (its removed cells and the marks file's rows
        included), so a paint never revives a removed cell's id.  Set at
        the load and after a Save that had to give painted cells new ids."""
        nid = getattr(self, "_next_label_id", None)
        lyr = getattr(self, "_stack_labels_layer", None)
        if not nid or lyr is None:
            return
        try:
            lyr.selected_label = int(nid)
        except Exception as exc:      # noqa: BLE001 -- a convenience
            print(f"[STEP4-LOAD] paint id not set: {exc!r}")

    def _start_region_counts(self, requests, stamp) -> None:
        """The ① counts of a workspace with results in ``regions/``, on a
        worker; an older batch's answer is dropped by its stamp."""
        worker = _RegionCountsWorker(str(self.working_dir), requests, stamp)
        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.counted.connect(self._on_region_counts)
        worker.counted.connect(thread.quit)
        threads = getattr(self, "_region_counts_threads", None)
        if threads is None:
            threads = self._region_counts_threads = []
        threads[:] = [(t, w) for t, w in threads if _alive(t)]
        threads.append((thread, worker))
        thread.start()

    def _on_region_counts(self, stamp, result) -> None:
        self._on_tier_counts_counted(stamp, result)

    def _stop_region_counts(self) -> None:
        """At shutdown: wait for a running region count (a short read)."""
        for thread, _worker in getattr(self, "_region_counts_threads", ()):
            try:
                thread.quit()
                thread.wait(5000)
            except RuntimeError:
                pass
        self._region_counts_threads = []
