"""Turn a screen recording into a help clip the guides can show.

    python scripts/help/make_clip.py rec.mp4 NAME [--start S] [--end S] [--crop W:H:X:Y]

NAME is the file name the card uses, in lower case with hyphens and named by
the move (``add-markers-click``; ``.gif`` is added).  The clip is written to
``docs/guides/media/NAME.gif`` next to this script's repository (``--out-dir``
to put it elsewhere), 600 px wide, 10 frames a second, with a 0.5 s still at
the start and a 1.5 s hold at the end, one colour palette, no dithering, and
no loop: it plays once.

When the file is over the budget (1.5 MiB) the chain is run again with fewer
frames a second (8, then 6) and fewer colours (128); if it still does not
fit, nothing is kept and the script says what to cut.  At the end it prints
the clip the way the guide check prints it, and the rules it breaks, if any.

ffmpeg: the one bundled with ``imageio-ffmpeg`` (``pip install
imageio-ffmpeg``, no admin rights needed), else an ``ffmpeg`` on the PATH.

Record with any screen recorder (Snipping Tool, OBS, ShareX).  Frame only the
tool and the thing it changes, at most 1200 px wide and no taller than 0.75 x
the width; ``--crop`` cuts a part out first (ffmpeg's crop: width, height,
left, top, in pixels of the recording).
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WIDTH = 600
OPEN_STILL = 0.5
END_HOLD = 1.5
#: (frames a second, colours), tried in this order until the clip fits
STEPS = ((10, 200), (8, 200), (8, 128), (6, 128))
NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def find_ffmpeg():
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg")


def load_help_quick():
    """The guide checker, loaded by file path (no napari import)."""
    p = REPO / "napari_epicycle" / "ui_shell" / "_help_quick.py"
    if p.is_file():
        spec = importlib.util.spec_from_file_location("_help_quick_for_clips", p)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod
    from napari_epicycle.ui_shell import _help_quick  # an installed copy
    return _help_quick


def filter_chain(fps, colours, crop=None):
    head = f"crop={crop}," if crop else ""
    return (f"{head}fps={fps},scale={WIDTH}:-1:flags=lanczos,"
            f"tpad=start_mode=clone:start_duration={OPEN_STILL}:"
            f"stop_mode=clone:stop_duration={END_HOLD},split[a][b];"
            f"[a]palettegen=max_colors={colours}:stats_mode=diff[p];"
            f"[b][p]paletteuse=dither=none:diff_mode=rectangle")


def run_ffmpeg(ff, src, dst, fps, colours, start=None, end=None, crop=None):
    cmd = [ff, "-hide_banner", "-loglevel", "error", "-y"]
    if start is not None:
        cmd += ["-ss", str(start)]
    if end is not None:
        cmd += ["-to", str(end)]
    # -loop -1: no loop extension, so the GIF plays once
    cmd += ["-i", str(src), "-filter_complex", filter_chain(fps, colours, crop),
            "-loop", "-1", str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg failed:\n" + (r.stderr or r.stdout).strip())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("recording", help="the screen recording (mp4, mkv, mov, ...)")
    ap.add_argument("name", help="the clip's name, e.g. add-markers-click")
    ap.add_argument("--start", type=float, help="seconds into the recording to start at")
    ap.add_argument("--end", type=float, help="seconds into the recording to stop at")
    ap.add_argument("--crop", help="W:H:X:Y, cut out of the recording first")
    ap.add_argument("--out-dir", help="where the clip goes (default: docs/guides/media)")
    a = ap.parse_args(argv)

    name = a.name[:-4] if a.name.lower().endswith(".gif") else a.name
    if not NAME_RE.match(name):
        print(f"The name {a.name!r} must be lower case words joined by hyphens "
              f"(add-markers-click).", file=sys.stderr)
        return 2
    src = Path(a.recording)
    if not src.is_file():
        print(f"No such recording: {src}", file=sys.stderr)
        return 2
    if a.crop and not re.match(r"^\d+:\d+:\d+:\d+$", a.crop):
        print("--crop is W:H:X:Y in whole pixels, e.g. 1000:700:200:150", file=sys.stderr)
        return 2
    ff = find_ffmpeg()
    if not ff:
        print("ffmpeg was not found.  Install it into this environment with:\n"
              "    pip install imageio-ffmpeg", file=sys.stderr)
        return 2
    hq = load_help_quick()
    out_dir = Path(a.out_dir) if a.out_dir else REPO / "docs" / "guides" / hq.MEDIA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{name}.gif"

    kept = None
    with tempfile.TemporaryDirectory() as tmp:
        for fps, colours in STEPS:
            trial = Path(tmp) / f"{name}.gif"
            try:
                run_ffmpeg(ff, src, trial, fps, colours, a.start, a.end, a.crop)
            except RuntimeError as exc:
                print(exc, file=sys.stderr)
                return 1
            f = hq.media_facts(trial)
            size = f["bytes"]
            print(f"  {fps} fps, {colours} colours: {f.get('width')}x{f.get('height')}, "
                  f"{f.get('seconds')} s, {size / 2**20:.2f} MiB")
            if f.get("height", 0) > hq.CLIP_MAX_HEIGHT:
                print(f"The clip is {f['height']} px high (at most {hq.CLIP_MAX_HEIGHT}): "
                      f"record or --crop a part no taller than 0.75 x its width.")
                return 1
            if f.get("seconds", 0) > hq.CLIP_MAX_SECONDS:
                print(f"The clip runs {f['seconds']} s with the holds (at most "
                      f"{hq.CLIP_MAX_SECONDS:.0f}): cut it shorter with --start / --end.")
                return 1
            if f.get("seconds", 0) < hq.CLIP_MIN_SECONDS:
                print(f"The clip runs {f['seconds']} s with the holds (at least "
                      f"{hq.CLIP_MIN_SECONDS:.0f}): record a little longer.")
                return 1
            if size <= hq.MAX_GIF_BYTES:
                if dst.exists():
                    try:
                        dst.unlink()
                    except PermissionError:
                        print(f"{dst} is in use: close the help window that shows it, "
                              f"then run this again.")
                        return 1
                shutil.copyfile(trial, dst)
                kept = dst
                break
        if kept is None:
            print("Even at 6 frames a second and 128 colours the clip is over 1.5 MiB.\n"
                  "Cut it shorter (--start / --end) or crop a smaller part (--crop).")
            return 1

    # what the guide check prints for a clip, and the rules it breaks
    f = hq.media_facts(kept)
    print(f"\nclip {hq.MEDIA_DIR}/{kept.name}: {f.get('width', '?')}x{f.get('height', '?')}, "
          f"{f.get('seconds', '?')} s, {f['bytes'] / 2**20:.2f} MiB, loop={f.get('loop')}")
    problems = hq.media_problems(kept)
    for pr in problems:
        print(f"  ERROR: {pr}")
    if problems:
        return 1
    print(f"  OK: written to {kept}\n"
          f"  A card shows it with:  ![What it shows, in a few words.]({hq.MEDIA_DIR}/{kept.name})\n"
          f"  Then run:  python -m napari_epicycle.ui_shell._help_quick check <the guide>.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
