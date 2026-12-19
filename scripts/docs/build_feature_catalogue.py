"""Write the feature catalogue guide, ``docs/guides/step3_feature_catalogue.md``.

The guide is generated, never edited by hand.  Its sources:

- ``docs/research/FEATURE_CATALOG.csv``: the feature table (definitions, units,
  the QC-score and shape-notebook flags, what each feature needs);
- ``napari_epicycle/segmentation/analysis_widget.py``: the feature groups and
  their order, as QC Settings and the Workbench show them (read as source text,
  so no Qt is loaded);
- ``napari_epicycle/fusion_reconstruction/qc_features.py``: the default QC-score
  features, the log and bounded sets, and the QC score itself (the worked
  example is computed by the real function, so a change to its maths changes
  the guide);
- ``scripts/docs/feature_catalogue_equations.py``: the hand-kept equations
  (matplotlib mathtext), plain sentences, units and readings;
- ``scripts/docs/feature_catalogue_template.md``: the guide's frame and prose.

Each equation is drawn to a PNG in ``docs/guides/catalogue/`` (light text on a
transparent ground, for the help window's dark page).  ``catalogue/index.json``
records each picture's source hash, so a picture is drawn again only when its
mathtext or the drawing style changes, and ``--check`` can tell a stale picture
without comparing pixels (which differ between matplotlib versions).

Usage, from the repository folder::

    python scripts/docs/build_feature_catalogue.py           # write the guide and pictures
    python scripts/docs/build_feature_catalogue.py --check   # exit 1 if anything is stale
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "docs" / "research" / "FEATURE_CATALOG.csv"
WIDGET = ROOT / "napari_epicycle" / "segmentation" / "analysis_widget.py"
QC_FEATURES = ROOT / "napari_epicycle" / "fusion_reconstruction" / "qc_features.py"
HERE = Path(__file__).resolve().parent
MAPPING = HERE / "feature_catalogue_equations.py"
TEMPLATE = HERE / "feature_catalogue_template.md"
GUIDE = ROOT / "docs" / "guides" / "step3_feature_catalogue.md"
IMG_DIR = ROOT / "docs" / "guides" / "catalogue"
INDEX = IMG_DIR / "index.json"
IMG_PREFIX = "catalogue/"

#: how every equation is drawn; part of each picture's hash
STYLE = {"fontset": "dejavusans", "family": "DejaVu Sans", "pt": 12.0,
         "dpi": 96, "colour": "#e6e6e6", "pad_px": 3, "gap_px": 8,
         "below_px": 6}
#: the help window's text column at its default size; no picture may be wider
#: (a wider one is shrunk to fit and its letters fall below the text's size)
MAX_IMG_WIDTH = 460

#: the channel section's heading (the page names each channel's group
#: ``Channel: <name>``)
CHANNEL_HEADING = "Channel groups"

#: each group's first sentence is what a folded section shows
CATEGORY_INTRO = {
    "Morphology": "How big the object is and how it fills its bounding box: "
                  "measured on the objects alone.",
    "Shape": "How the object is proportioned: its box's sides, the ellipsoid "
             "that matches its spread of mass and the inertia values behind "
             "it, and how round and how filled out it is.",
    "Orientation": "Which way the object's three axes point, and how far its "
                   "long axis tilts from z.",
    "Surface": "The object's real surface, from a triangle mesh over it, "
               "against a ball's.",
    "Probability": "How sure the reconstruction was, from the probability file "
                   "Reconstruct writes: blank without one.",
    "Neighbors": "Who the object's neighbours are and how close, found by "
                 "growing the object outward one voxel at a time.",
    "Neighbor layers": "Whether the object keeps the same neighbours from its "
                       "bottom to its top.",
    "Overlap with other run": "Columns that compare the object with another run "
                              "of the same patch, not measures of the object "
                              "alone.",
    "Skeleton": "The object's skeleton: the ridge of its distance map, and how "
                "it branches.",
    "Cross-Section": "How the object's slice area changes from its bottom to its "
                     "top, for epithelial polarity.",
    "Composites": "Scores built from other features: the QC score and four "
                  "named signals for merges, fragments, boundaries and shape.",
    "Position": "Where the object sits in the patch.",
    CHANNEL_HEADING: "Brightness inside each object, one set of eleven columns "
                     "per intensity channel ticked in QC Settings.",
}

#: what each default QC-score feature stands for
QC_DEFAULT_ROLE = {
    "area": "size",
    "extent": "how it fills its box",
    "equivalent_diameter": "size as a length",
    "aspect_ratio": "box elongation (for z_ and xy_elongation)",
    "true_sphericity": "surface shape (for sphericity, roughness)",
    "solidity": "concavity (for fill_ratio, ellipsoid_solidity)",
    "major_axis_z_angle": "tilt",
    "inertia_elongation": "elongation (for the axis lengths, flatness)",
    "surface_area": "surface size",
    "neighbor_count": "neighbours",
    "nearest_neighbor_distance": "gap to the nearest neighbour",
    "skeleton_branches": "branching",
    "prob_mean": "confidence (probability file)",
    "prob_boundary_drop": "core against edge (probability file)",
    "prob_boundary_entropy": "edge uncertainty (probability file)",
}

#: the methods list: which function computes each group
WHERE = [
    ("Morphology, Shape, Orientation, Position", "extract_features (scikit-image regionprops, then derived columns)"),
    ("discrete_compactness", "compute_discrete_compactness"),
    ("Surface, solidity, true_sphericity", "compute_surface_features (marching cubes; the hull on surface voxels)"),
    ("Probability", "compute_probability_features"),
    ("Neighbors, Neighbor layers", "compute_neighbor_features (rings grown to the neighbour radius)"),
    ("Skeleton", "compute_skeleton_features"),
    ("Cross-Section", "compute_cross_section_features"),
    ("merge_signal, fragment_signal, boundary_confidence, shape_abnormality", "compute_named_composites"),
    ("qc_score", "compute_composite_score (with the robust standardisation)"),
    ("Channel groups", "compute_channel_intensity"),
]

NEEDS = {
    "none": "the objects",
    "probability_volume": "a probability file",
    "per_channel_image": "a ticked intensity channel",
    "intensity_image": "an intensity image",
}

#: the worked example: nine objects, three features (label 9 is a merge)
EXAMPLE = {
    "area": [410, 450, 480, 500, 520, 540, 560, 600, 1150],
    "solidity": [0.93, 0.91, 0.94, 0.92, 0.95, 0.90, 0.93, 0.92, 0.64],
    "true_sphericity": [0.81, 0.83, 0.80, 0.84, 0.82, 0.85, 0.79, 0.83, 0.58],
}
EXAMPLE_ROWS = (4, 9)   # 1-based objects shown in the table

QC_FULL = [
    r"\mathrm{QC} = \dfrac{1}{K}\sum_{k=1}^{K} |\tilde z_k|",
    r"\tilde z_k = \mathrm{clip}\left(\dfrac{\tilde x_k - \mathrm{median}_k}"
    r"{1.4826\ \mathrm{MAD}_k},\ -10,\ 10\right)",
    r"\tilde x_k = \log(1 + x_k)\ \ \mathrm{for\ size\ and\ skewed\ "
    r"features,\ else}\ \ x_k",
    r"\mathrm{MAD}_k = \mathrm{median}\ |\tilde x_k - \mathrm{median}_k|"
    r"\ \ \mathrm{over\ the\ patch}",
]
QC_PCA = [
    r"\mathrm{QC}_{\mathrm{pca}} = d - \min_{\mathrm{patch}}\ d,\qquad "
    r"d = \sqrt{\sum_{j=1}^{N} u_j^{2}}",
]


# --------------------------------------------------------------- sources --
def _load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def mapping():
    return _load_by_path("_feature_catalogue_equations", MAPPING)


def qc_features():
    return _load_by_path("_catalogue_qc_features", QC_FEATURES)


def csv_rows() -> dict:
    with open(CSV_PATH, encoding="utf-8", newline="") as f:
        return {r["feature"]: r for r in csv.DictReader(f)}


def widget_tables() -> tuple:
    """``(_FEATURE_CATEGORIES, _CATEGORY_ORDER)`` read from the source text."""
    tree = ast.parse(WIDGET.read_text(encoding="utf-8"))
    names = {}

    def value(node):
        if isinstance(node, ast.Name):
            return names[node.id]
        if isinstance(node, ast.List):
            return [value(e) for e in node.elts]
        if isinstance(node, ast.Dict):
            return {value(k): value(v) for k, v in zip(node.keys, node.values)}
        return ast.literal_eval(node)

    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("_FEATURE_CATEGORIES", "_MATCH_CATEGORY",
                        "_CATEGORY_ORDER"):
                names[name] = value(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and node.target.id == "_MATCH_CATEGORY":
            names["_MATCH_CATEGORY"] = value(node.value)
    return names["_FEATURE_CATEGORIES"], names["_CATEGORY_ORDER"]


# ---------------------------------------------------------- the pictures --
def image_hash(lines) -> str:
    blob = json.dumps({"lines": list(lines), "style": STYLE}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def image_name(key: str) -> str:
    safe = key.replace("<", "").replace(">", "").replace("-", "_")
    return f"{safe}.png"


def _render_line(line):
    """One mathtext line as a PIL image, cropped to its ink plus a pad."""
    import io
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties
    from PIL import Image

    with matplotlib.rc_context({"mathtext.fontset": STYLE["fontset"]}):
        fig = Figure(figsize=(10, 1), dpi=STYLE["dpi"])
        fig.patch.set_alpha(0)
        prop = FontProperties(family=STYLE["family"], size=STYLE["pt"])
        fig.text(0.0, 0.5, f"${line}$", fontproperties=prop,
                 color=STYLE["colour"], va="center")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=STYLE["dpi"], transparent=True,
                    bbox_inches="tight", pad_inches=STYLE["pad_px"] / STYLE["dpi"],
                    metadata={"Software": None})
    buf.seek(0)
    return Image.open(buf).convert("RGBA")


def render(lines, path: Path) -> None:
    """Draw *lines* one under another, left-aligned, ``gap_px`` apart, with
    ``below_px`` of room under the last (the window adds no space under a
    picture)."""
    from PIL import Image

    parts = [_render_line(ln) for ln in lines]
    w = max(p.width for p in parts)
    h = sum(p.height for p in parts) + STYLE["gap_px"] * (len(parts) - 1)         + STYLE["below_px"]
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    y = 0
    for p in parts:
        out.alpha_composite(p, (0, y))
        y += p.height + STYLE["gap_px"]
    path.parent.mkdir(parents=True, exist_ok=True)
    out.save(path, format="PNG", optimize=True)


def wanted_images(m) -> dict:
    """{picture key: mathtext lines} of every picture the guide shows."""
    out = {"qc_score_full": QC_FULL, "qc_score_pca": QC_PCA,
           "channel_boundary_interior_ratio": m.CHANNEL_MATH}
    for name, e in m.ENTRIES.items():
        if "family" in e:
            continue
        if e["math"] != m.WORDS:
            out[name] = e["math"]
    for fam, e in m.FAMILIES.items():
        if e["math"] != m.WORDS:
            out["family_" + fam] = e["math"]
    return out


# -------------------------------------------------------------- the text --
def _fmt(x, nd=3) -> str:
    s = f"{x:.{nd}f}".rstrip("0").rstrip(".")
    return s.replace("-", "−")


def worked_example(q) -> str:
    """The QC score of a toy patch, computed by the plugin's own function;
    the table's numbers are checked against it."""
    import numpy as np
    import pandas as pd

    feats = list(EXAMPLE)
    df = pd.DataFrame(EXAMPLE)
    q.compute_composite_score(df, method="zscore", features=feats)
    X = df[feats].values.astype(np.float64)
    z = q._robust_standardize(X.copy(), feats)
    logged = [f in q.LOG_TRANSFORM_FEATURES for f in feats]
    rows = {"Scored as": [], "Patch median": [], "Spread": []}
    shown = {}
    for j, f in enumerate(feats):
        col = X[:, j].copy()
        if logged[j]:
            col = np.log1p(col)
        med = float(np.median(col))
        spread = float(np.median(np.abs(col - med)) * 1.4826)
        rows["Scored as"].append("log(1 + x)" if logged[j] else "as measured")
        rows["Patch median"].append(_fmt(med))
        rows["Spread"].append(_fmt(spread, 4))
        for lab in EXAMPLE_ROWS:
            raw = (col[lab - 1] - med) / spread
            zz = float(np.clip(raw, -10, 10))
            assert abs(zz - z[lab - 1, j]) < 1e-9, (f, lab, zz, z[lab - 1, j])
            note = _fmt(zz, 2)
            if raw != zz:
                note += f" (clipped from {_fmt(raw, 1)})"
            shown.setdefault(lab, []).append((X[lab - 1, j], note))
    head = "| | " + " | ".join(feats) + " |"
    lines = [head, "|---" * (len(feats) + 1) + "|"]
    for k, vals in rows.items():
        lines.append(f"| {k} | " + " | ".join(vals) + " |")
    for lab in EXAMPLE_ROWS:
        lines.append(f"| Label {lab}: value | " + " | ".join(
            _fmt(v, 2) for v, _n in shown[lab]) + " |")
        lines.append(f"| Label {lab}: z | " + " | ".join(
            n for _v, n in shown[lab]) + " |")
    table = "\n".join(lines)
    scores = {lab: float(df["qc_score"].iloc[lab - 1]) for lab in EXAMPLE_ROWS}
    a, b = EXAMPLE_ROWS
    za = " + ".join(_fmt(abs(float(z[a - 1, j])), 2) for j in range(len(feats)))
    zb = " + ".join(_fmt(abs(float(z[b - 1, j])), 2) for j in range(len(feats)))
    order = df["qc_score"].rank(method="min").astype(int).tolist()
    text = (
        f"{table}\n\n"
        f"Label {a}'s QC score is ({za}) / {len(feats)} = {_fmt(scores[a], 2)}: "
        f"typical.  Label {b}'s is ({zb}) / {len(feats)} = {_fmt(scores[b], 2)}, "
        f"the highest of the nine (rank {order[b - 1]} of {len(df)} from the "
        f"lowest).  Its solidity alone sits far enough out to be clipped at 10, "
        f"so one feature cannot carry the score by itself; the other two still "
        f"put it far above the rest.")
    return text


def qc_default_table(q, rows) -> str:
    lines = ["| Feature | Stands for |", "|---|---|"]
    for f in q.PCA_FEATURES:
        if f not in QC_DEFAULT_ROLE:
            raise SystemExit(f"no QC_DEFAULT_ROLE for default feature {f}")
        lines.append(f"| {f} | {QC_DEFAULT_ROLE[f]} |")
    return "\n".join(lines)


def scored_as(name, q) -> str:
    if name in q.LOG_TRANSFORM_FEATURES:
        return "log(1 + x), always"
    if name in q.BOUNDED_FEATURES:
        return "as measured (bounded, never logged)"
    return "log(1 + x) when skewed in the patch, else as measured"


def facts(name, e, row, q, *, family=False) -> str:
    parts = [f"*Units:* {e['units']}"]
    if name not in ("qc_score",) and not name.startswith("match"):
        parts.append(f"*Scored as:* {scored_as(name, q)}")
    if name in q.PCA_FEATURES:
        parts.append("*In the default QC score*")
    if row is not None and row.get("in_morphospace") == "1":
        parts.append("*In the shape notebook*")
    if row is not None:
        need = row["requires_optional_input"]
        need = NEEDS.get(need, "the objects (some parts use other features)")
    elif name.startswith("match"):
        need = "two runs of the patch"
    else:
        need = "the objects"
    parts.append(f"*Needs:* {need}")
    return " · ".join(parts)


def block(heading, e, m, img_key, fact_line, link=None) -> str:
    out = [f"### {heading}", "", e["plain"], ""]
    if e["math"] == m.WORDS:
        out += [f"*Definition:* {e['words']}", ""]
    else:
        out += [f"![{heading}]({IMG_PREFIX}{image_name(img_key)})", ""]
    if e.get("where"):
        out += [e["where"], ""]
    if e.get("reading"):
        out += [f"*Reading it:* {e['reading']}", ""]
    if link:
        out += [f"See [{link[0]}]({link[1]}) in QC Features.", ""]
    out += [fact_line, ""]
    return "\n".join(out)


def sections(m, q, rows, cats, order) -> str:
    out = []
    groups = {c: [f for f, cc in cats.items() if cc == c] for c in order}
    for cat in order:
        feats = groups[cat]
        if not feats:
            continue
        out += [f"## {cat}", "", CATEGORY_INTRO[cat], ""]
        done_fam = set()
        for f in feats:
            e = m.ENTRIES[f]
            if "family" in e:
                fam = e["family"]
                if fam in done_fam:
                    continue
                done_fam.add(fam)
                fe = m.FAMILIES[fam]
                first = next(x for x in feats if m.ENTRIES[x].get("family") == fam)
                out.append(block(fe["heading"], fe, m, "family_" + fam,
                                 facts(first, fe, rows.get(first), q,
                                       family=True), fe.get("link")))
                continue
            out.append(block(f, e, m, f, facts(f, e, rows.get(f), q)))
    out.append(channel_section(m, rows))
    return "\n".join(out).rstrip("\n")


def channel_section(m, rows) -> str:
    chan = [f for f in rows if f.startswith("<channel>")]
    lines = [f"## {CHANNEL_HEADING}", "", CATEGORY_INTRO[CHANNEL_HEADING], "",
             "Each channel ticked under Intensity channels in QC Settings gets "
             "a group of its own, shown as Channel: and the channel's name.  "
             "Its columns start with the channel's name, written `<name>` below.  "
             "All of them need that channel; none is in the default QC score, "
             "and each is scored as log(1 + x) when skewed in the patch.", "",
             "| Column | Definition |", "|---|---|"]
    for f in chan:
        suffix = f[len("<channel>"):]
        lines.append(f"| `<name>{suffix}` | {m.CHANNEL_WORDS[suffix]} |")
    lines += ["", "The shell and the inside, and the ratio a merge pulls "
              "toward 1:", "",
              f"![boundary over interior]({IMG_PREFIX}"
              f"{image_name('channel_boundary_interior_ratio')})", "",
              "*Reading it:* on a membrane channel the shell is bright and the "
              "inside dark, so the ratio is well above 1 (often 2 to 10).  About "
              "1: a membrane runs through the object's inside, the mark of two "
              "cells merged.  Low z_intensity_variation is even staining; high "
              "is a bright band at one height, often the membrane between two "
              "stacked cells.", ""]
    plain = [f for f, r in rows.items()
             if r["requires_optional_input"] == "intensity_image"]
    lines += ["Some tables carry the same measures without a channel name, "
              "on their one intensity image: " + ", ".join(plain) + ".  They "
              "are defined as above.", ""]
    return "\n".join(lines)


def where_table() -> str:
    lines = ["| Features | Function |", "|---|---|"]
    lines += [f"| {a} | {b} |" for a, b in WHERE]
    return "\n".join(lines)


def build_text(m=None, q=None) -> str:
    m = m or mapping()
    q = q or qc_features()
    rows = csv_rows()
    cats, order = widget_tables()
    text = TEMPLATE.read_text(encoding="utf-8")
    subs = {
        "{{QC_DEFAULT_TABLE}}": qc_default_table(q, rows),
        "{{QC_EXAMPLE}}": worked_example(q),
        "{{SECTIONS}}": sections(m, q, rows, cats, order),
        "{{WHERE_TABLE}}": where_table(),
        "{{IMG:qc_score_full}}": f"![The QC score]({IMG_PREFIX}"
                                 f"{image_name('qc_score_full')})",
        "{{IMG:qc_score_pca}}": f"![The pca method]({IMG_PREFIX}"
                                f"{image_name('qc_score_pca')})",
    }
    for k, v in subs.items():
        if k not in text:
            raise SystemExit(f"template lacks {k}")
        text = text.replace(k, v)
    if "{{" in text:
        raise SystemExit("template has an unknown placeholder")
    return text.rstrip("\n") + "\n"


# ------------------------------------------------------------------ main --
def stale(m=None, q=None) -> list:
    """Every reason the committed guide or pictures differ from the sources."""
    m = m or mapping()
    problems = []
    want_text = build_text(m, q)
    have = GUIDE.read_text(encoding="utf-8") if GUIDE.exists() else None
    if have != want_text:
        problems.append(f"{GUIDE.name} differs from what the sources give")
    want = {image_name(k): image_hash(v) for k, v in wanted_images(m).items()}
    try:
        index = json.loads(INDEX.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        index = {}
    for name, h in sorted(want.items()):
        if not (IMG_DIR / name).is_file():
            problems.append(f"catalogue/{name} is missing")
        elif index.get(name) != h:
            problems.append(f"catalogue/{name} was drawn from other mathtext")
    extra = sorted(p.name for p in IMG_DIR.glob("*.png") if p.name not in want) \
        if IMG_DIR.is_dir() else []
    problems += [f"catalogue/{n} is not used by the guide" for n in extra]
    return problems


def write(force=False) -> None:
    m = mapping()
    q = qc_features()
    want = wanted_images(m)
    try:
        index = json.loads(INDEX.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        index = {}
    new_index = {}
    drawn = 0
    for key, lines in sorted(want.items()):
        name = image_name(key)
        h = image_hash(lines)
        path = IMG_DIR / name
        if force or index.get(name) != h or not path.is_file():
            render(lines, path)
            drawn += 1
        new_index[name] = h
    for p in IMG_DIR.glob("*.png"):
        if p.name not in new_index:
            p.unlink()
    INDEX.write_text(json.dumps(new_index, indent=1, sort_keys=True) + "\n",
                     encoding="utf-8", newline="\n")
    GUIDE.write_text(build_text(m, q), encoding="utf-8", newline="\n")
    wide = []
    from PIL import Image
    for name in new_index:
        with Image.open(IMG_DIR / name) as im:
            if im.width > MAX_IMG_WIDTH:
                wide.append(f"{name}: {im.width} px")
    print(f"wrote {GUIDE.relative_to(ROOT)}; drew {drawn} of "
          f"{len(new_index)} pictures")
    if wide:
        print("WIDER THAN THE COLUMN:", *wide, sep="\n  ")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true",
                    help="exit 1 when the guide or a picture is stale")
    ap.add_argument("--force", action="store_true", help="draw every picture")
    a = ap.parse_args(argv)
    if a.check:
        problems = stale()
        for p in problems:
            print("STALE:", p)
        print("OK" if not problems else
              "run python scripts/docs/build_feature_catalogue.py")
        return 1 if problems else 0
    write(force=a.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
