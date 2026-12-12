import shutil
from pathlib import Path

from setuptools import setup, find_packages
from setuptools.command.build_py import build_py

# Name/version/metadata live in setup.cfg. setup.py is here to express the
# find_packages include-list, which covers BOTH `napari_epicycle/` (the UI layer)
# AND `packages/` (the business-logic packages), and to ship the help guides.
#
# If `packages/` is ever renamed (e.g. to `epicycle_core/`), update the include
# list below.


#: the guide files that ship (top level of docs/guides/ and GUIDE_SUBDIRS)
GUIDE_SUFFIXES = {".md", ".png", ".gif", ".jpg", ".svg", ".webp"}
#: media/ also ships each clip's sidecar (the click times on its seek bar)
MEDIA_SUFFIXES = GUIDE_SUFFIXES | {".json"}
#: the subfolders of docs/guides/ that ship (the catalogue's equation
#: pictures and their index.json sit in catalogue/)
GUIDE_SUBDIRS = ("media", "catalogue")


class BuildPyWithGuides(build_py):
    """Copy docs/guides/*.md (and the clips in docs/guides/media/, the
    pictures in docs/guides/catalogue/) into the BUILD dir as
    napari_epicycle/guides/.

    The source tree stays clean (docs/guides/ is the single source of truth);
    the installed copy is found by napari_epicycle.ui_shell._guides.guides_dir.
    """

    def run(self):
        super().run()
        src = Path(__file__).resolve().parent / "docs" / "guides"
        dst = Path(self.build_lib) / "napari_epicycle" / "guides"
        # build/ persists between in-tree builds: start empty so a guide
        # deleted or renamed in docs/guides does not ship from a stale copy.
        if dst.is_dir():
            shutil.rmtree(dst)
        if not src.is_dir():
            self.warn("docs/guides not found: the built package has NO help "
                      "guides (the ? buttons will show a placeholder)")
            return
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            if f.is_file() and f.suffix.lower() in GUIDE_SUFFIXES:
                shutil.copy2(f, dst / f.name)
        # one level of subfolder: the help cards' clips and stills, and the
        # feature catalogue's drawn equations
        for sub in GUIDE_SUBDIRS:
            folder = src / sub
            if not folder.is_dir():
                continue
            (dst / sub).mkdir(exist_ok=True)
            for f in folder.iterdir():
                if f.is_file() and f.suffix.lower() in MEDIA_SUFFIXES:
                    shutil.copy2(f, dst / sub / f.name)


setup(
    packages=find_packages(include=[
        'napari_epicycle', 'napari_epicycle.*',
        'packages', 'packages.*',
    ]),
    cmdclass={'build_py': BuildPyWithGuides},
)
