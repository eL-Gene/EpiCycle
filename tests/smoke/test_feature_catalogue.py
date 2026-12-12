"""The feature catalogue guide (Qt-free).

``docs/guides/step3_feature_catalogue.md`` and its equation pictures in
``docs/guides/catalogue/`` are written by ``scripts/docs/build_feature_catalogue.py``
from the feature table, the page's feature groups, the QC-score code and a
hand-kept equation file.  These tests hold the committed guide to its sources,
every feature the page can show to one block, and the pictures to the window's
column and a size budget.  The generator and the guide checker are loaded by
file path, so no napari or Qt is imported.
"""
import csv
import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GUIDES = ROOT / "docs" / "guides"
GUIDE = GUIDES / "step3_feature_catalogue.md"
IMG_DIR = GUIDES / "catalogue"
#: the whole picture folder, and one picture (every install downloads them)
CATALOGUE_BUDGET = 1024 * 1024
PICTURE_LIMIT = 32 * 1024
#: the help window's jump list stays readable up to here
MAX_SECTIONS = 25


def _load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def gen():
    pytest.importorskip("pandas")
    return _load("_catalogue_builder_under_test",
                 ROOT / "scripts" / "docs" / "build_feature_catalogue.py")


@pytest.fixture(scope="module")
def m(gen):
    return gen.mapping()


@pytest.fixture(scope="module")
def text():
    return GUIDE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def headings(text):
    """Every feature name a ``###`` heading carries (a family's heading names
    several, comma-separated)."""
    out = set()
    for line in text.splitlines():
        if line.startswith("### "):
            out.update(n.strip() for n in line[4:].split(","))
    return out


def test_the_committed_guide_and_pictures_match_their_sources(gen, m):
    """The drift guard: regenerate in memory and compare.  On failure run
    ``python scripts/docs/build_feature_catalogue.py`` and commit the result."""
    assert gen.stale(m) == []


def test_every_feature_of_the_page_has_one_block_and_nothing_else_does(
        gen, headings):
    cats, _order = gen.widget_tables()
    assert set(cats) == headings, (
        "on the page, not in the guide: %s; in the guide, not on the page: %s"
        % (sorted(set(cats) - headings), sorted(headings - set(cats))))


def test_every_row_of_the_feature_table_is_in_the_guide(gen, text, headings):
    rows = gen.csv_rows()
    assert len(rows) == 86
    for name, r in rows.items():
        if name.startswith("<channel>"):
            assert f"`<name>{name[len('<channel>'):]}`" in text, name
        elif r["requires_optional_input"] == "intensity_image":
            assert re.search(rf"\b{re.escape(name)}\b", text), name
        else:
            assert name in headings, name


def test_every_page_feature_has_a_complete_entry(gen, m):
    cats, _order = gen.widget_tables()
    assert set(m.ENTRIES) == set(cats)
    for name, e in m.ENTRIES.items():
        if "family" in e:
            assert e["family"] in m.FAMILIES, name
            e = m.FAMILIES[e["family"]]
        for key in ("plain", "math", "units"):
            assert e.get(key), (name, key)
        assert e["plain"].endswith("."), name
        if e["math"] == m.WORDS:
            assert e.get("words", "").endswith("."), name
        else:
            assert isinstance(e["math"], list) and all(e["math"]), name
            assert not any("$" in ln for ln in e["math"]), name


def test_every_channel_suffix_has_its_words(gen, m):
    rows = gen.csv_rows()
    suffixes = {f[len("<channel>"):] for f in rows if f.startswith("<channel>")}
    assert suffixes == set(m.CHANNEL_WORDS)


def test_the_default_score_flags_match_the_code(gen):
    """The table's in_composite_qc flags are the code's default score features,
    and every one of them has its line in the guide's table."""
    q = gen.qc_features()
    rows = gen.csv_rows()
    flagged = {f for f, r in rows.items() if r["in_composite_qc"] == "1"}
    assert flagged == set(q.PCA_FEATURES)
    assert len(q.PCA_FEATURES) == 15
    assert set(gen.QC_DEFAULT_ROLE) == set(q.PCA_FEATURES)


def test_every_picture_the_guide_shows_exists_fits_and_is_small(text):
    Image = pytest.importorskip("PIL.Image")
    shown = re.findall(r"!\[[^\]]*\]\((catalogue/[^)\s]+)\)", text)
    assert len(shown) >= 60
    total = 0
    for rel in sorted(set(shown)):
        p = GUIDES / rel
        assert p.is_file(), rel
        size = p.stat().st_size
        assert size <= PICTURE_LIMIT, (rel, size)
        with Image.open(p) as im:
            assert im.width <= 460, (rel, im.width)
            assert im.mode in ("RGBA", "LA", "P"), (rel, im.mode)
    for p in IMG_DIR.iterdir():
        total += p.stat().st_size
    assert total <= CATALOGUE_BUDGET, total


def test_the_guide_validates_and_stays_within_the_window_s_limits(text):
    hq = _load("_epicycle_help_quick_under_test",
               ROOT / "napari_epicycle" / "ui_shell" / "_help_quick.py")
    assert hq.validate_guide(GUIDE, GUIDES) == []
    n = sum(1 for ln in text.splitlines() if ln.startswith("## "))
    assert 3 <= n <= MAX_SECTIONS, n
    # a straight double quote in a guide reads as a sentence quoted from the
    # screen; the catalogue quotes none
    assert '"' not in text
    # markdown would read an angle-bracket word outside code as HTML and drop it
    no_code = re.sub(r"`[^`]*`", "", text)
    no_code = re.sub(r"<!--.*?-->", "", no_code, flags=re.S)
    assert not re.search(r"<[A-Za-z/]", no_code)


def test_the_pictures_are_git_tracked_and_unmodified():
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    for p in sorted(IMG_DIR.iterdir()):
        rel = p.relative_to(ROOT).as_posix()
        r = subprocess.run(["git", "ls-files", "--error-unmatch", rel],
                           cwd=ROOT, capture_output=True)
        assert r.returncode == 0, f"{rel} is not git-tracked"
        r = subprocess.run(["git", "diff", "--quiet", "--", rel], cwd=ROOT)
        assert r.returncode == 0, f"{rel} has uncommitted changes"


def test_the_feature_table_is_read_not_written(gen):
    """The generator never writes the feature table (a contract the engine's
    parity test reads)."""
    src = (ROOT / "scripts" / "docs" / "build_feature_catalogue.py").read_text(
        encoding="utf-8")
    assert "CSV_PATH.write" not in src and 'open(CSV_PATH, "w' not in src
    with open(gen.CSV_PATH, encoding="utf-8", newline="") as f:
        assert next(csv.reader(f))[0] == "feature"
