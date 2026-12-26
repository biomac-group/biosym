# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

import os

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import re
import sys
import tomllib as toml
import zipfile
from datetime import datetime
from pathlib import Path

CONF_FILE = Path(__file__).resolve()
DOCS_DIR = CONF_FILE.parent
ROOT_DIR = DOCS_DIR.parent
ON_RTD = os.environ.get("READTHEDOCS") == "True"
ON_GITHUB_ACTIONS = os.environ.get("GITHUB_ACTIONS") == "true"
USE_COMMITTED_GALLERY = ON_RTD or ON_GITHUB_ACTIONS or os.environ.get("BIOSYM_USE_COMMITTED_GALLERY") == "1"

sys.path.insert(0, str(DOCS_DIR))
sys.path.insert(0, str(ROOT_DIR))


URL = "https://github.com/biomac-group/biosym"

# -- Project information -----------------------------------------------------

# Info from pyproject.toml config:
with (ROOT_DIR / "pyproject.toml").open("rb") as pyproject_file:
    info = toml.load(pyproject_file)["project"]

project = info["name"]
author = "biosym contributors"  # No authors field in project config
release = info["version"]

copyright = f"2025 - {datetime.now().year}, BioMAC group, FAU"

# -- Copy the README and Changelog and fix image path --------------------------------------
with (ROOT_DIR / "README.md").open() as f:
    out = f.read()
with (DOCS_DIR / "README.md").open("w+") as f:
    f.write(out)

with (ROOT_DIR / "CHANGELOG.md").open() as f:
    out = f.read()
with (DOCS_DIR / "CHANGELOG.md").open("w+") as f:
    f.write(out)

# -- Bundle downloadable model files for the docs -----------------------------

DOWNLOADS_DIR = DOCS_DIR / "_generated_downloads"
DOWNLOADS_DIR.mkdir(exist_ok=True)

MODELS_SRC = ROOT_DIR / "tests" / "models"
SIPP_SRC = DOCS_DIR / "_models" / "sipp_runmad"


def _bundle(folder, names, prefix=""):
    """Return (path, archive name) pairs for the files ``names`` of ``folder``."""
    return [(folder / n, prefix + n) for n in names]


# archive name -> list of (source path, path inside the archive); files are zipped flat unless the name has a folder
MODEL_BUNDLES = {
    "gait2d.zip": _bundle(
        MODELS_SRC / "gait2d",
        ["gait2d.yaml", "gait2d.xml", "gait2d_actuators.xml", "gait2d_ground_contact.xml"],
    ),
    "gait2d_huntcrossley.zip": _bundle(
        MODELS_SRC / "gait2d_huntcrossley",
        ["gait2d_huntcrossley.yaml", "gait2d.xml", "gait2d_actuators.xml", "gait2d_ground_contact_huntcrossley.xml"],
    ),
    "gait2d_torque.zip": _bundle(
        MODELS_SRC / "gait2d_torque",
        ["gait2d_torque.yaml", "gait2d_torque.xml", "gait2d_actuators.xml", "gait2d_contact.xml"],
    ),
    "pendulum.zip": _bundle(MODELS_SRC, ["pendulum.xml", "pendulum_3d.xml"]),
    "gait3d_pelvis213.zip": _bundle(MODELS_SRC, ["gait3d_pelvis213.osim"]),
    "sipp_runmad.zip": _bundle(
        SIPP_SRC,
        [
            "sipp_runmad.yaml",
            "sipp_runmad.osim",
            "contact_implicit.xml",
        ],
    )
    + [(f, f"Geometry/{f.name}") for f in sorted((SIPP_SRC / "Geometry").glob("*.vtp"))],
}

# The examples package: every example script with the models and data it loads, in the layout of the repository, so the
# paths inside the scripts and setup files work after unzipping. The stored results of the solves are not included.
EXAMPLES_README = """biosym examples

Install biosym (pip install biosym), unpack this folder and run a script from inside it:

    cd biosym_examples
    python examples/basic/02_predictive_simulation_2d.py

The 3D examples and the sprint start need a solver with the HSL linear solvers (see the biosym documentation).
"""


def _tree(folder, prefix, skip=("__pycache__", "_results")):
    """Return (path, archive name) pairs for all files below ``folder``, left out: names in ``skip``."""
    return [
        (f, f"biosym_examples/{prefix}/{f.relative_to(folder).as_posix()}")
        for f in sorted(folder.rglob("*"))
        if f.is_file() and not any(part in skip or part.startswith(".") for part in f.relative_to(folder).parts)
    ]


_EXAMPLE_DATA = ["marker_data.trc", "grf_data.mot", "ik_data.mot", "gait_avg_joint_angles.mot", "gait_avg_grf.mot",
                 "fukuchi_running_3_5ms.npz", "uphill_walking.trc", "uphill_walking_grf.mot", "uphill_walking_ik.mot"]
MODEL_BUNDLES["biosym_examples.zip"] = (
    _tree(ROOT_DIR / "examples", "examples")
    + _tree(SIPP_SRC, "docs/_models/sipp_runmad")
    + _tree(MODELS_SRC / "gait2d", "tests/models/gait2d")
    + _tree(MODELS_SRC / "gait2d_huntcrossley", "tests/models/gait2d_huntcrossley")
    + _tree(MODELS_SRC / "gait2d_torque", "tests/models/gait2d_torque")
    + _bundle(MODELS_SRC, ["pendulum.xml", "pendulum_3d.xml"], "biosym_examples/tests/models/")
    + _bundle(
        ROOT_DIR / "tests" / "collocation",
        ["standing2d.yaml", "walking2d_tracking.yaml"],
        "biosym_examples/tests/collocation/",
    )
    + _bundle(ROOT_DIR / "example_data", _EXAMPLE_DATA, "biosym_examples/example_data/")
)

for archive_name, files in MODEL_BUNDLES.items():
    with zipfile.ZipFile(DOWNLOADS_DIR / archive_name, "w", zipfile.ZIP_DEFLATED) as archive:
        for file_path, arcname in files:
            archive.write(file_path, arcname=arcname)
        if archive_name == "biosym_examples.zip":
            archive.writestr("biosym_examples/README.txt", EXAMPLES_README)

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    # "sphinx.ext.linkcode",  # Temporarily disabled due to Constants.actuator_model issue
    "sphinx.ext.doctest",
    "sphinx.ext.intersphinx",
    # "sphinx.ext.imgconverter",
    "sphinx_gallery.gen_gallery",
    "recommonmark",
]

if not ON_RTD:
    extensions.append("numpydoc")

autodoc_mock_imports = []
if ON_RTD:
    # Annotations such as `np.ndarray | None` or `str | pd.DataFrame` are evaluated at import; a mocked class must support `|`.
    import importlib

    _autodoc_mock = importlib.import_module("sphinx.ext.autodoc.mock")   # `from sphinx.ext.autodoc import mock` is a function

    _autodoc_mock._MockObject.__or__ = lambda self, other: self
    _autodoc_mock._MockObject.__ror__ = lambda self, other: self
    autodoc_mock_imports = [
        "absl",
        "absl.logging",
        "cloudpickle",
        "cyipopt",
        "dash",
        "dash_ag_grid",
        "flax",
        "flatbuffers",
        "jax",
        "jax.export",
        "jax.numpy",
        "matplotlib",
        "matplotlib.pyplot",
        "numpy",
        "numpy.linalg",
        "opensim",
        "pandas",
        "plotly",
        "scipy",
        "scipy.optimize",
        "scipy.signal",
        "viser",
        "bpy",
        "sympy",
        "sympy.physics",
        "sympy.physics.mechanics",
        "tqdm",
        "yaml",
    ]

# this is needed for some reason...
# see https://github.com/numpy/numpydoc/issues/69
numpydoc_class_members_toctree = False
numpydoc_show_class_members = False   # no table of methods under every class
napoleon_numpy_docstring = True
napoleon_google_docstring = False

# Taken from sklearn config
# For maths, use mathjax by default and svg if NO_MATHJAX env variable is set
# (useful for viewing the doc offline)
if os.environ.get("NO_MATHJAX"):
    extensions.append("sphinx.ext.imgmath")
    imgmath_image_format = "svg"
    mathjax_path = ""
else:
    extensions.append("sphinx.ext.mathjax")
    mathjax_path = "https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"

autodoc_default_options = {
    "members": True,
    "inherited-members": True,
    "special_members": True,
}
# autodoc_typehints = 'description'  # Does not work as expected. Maybe try at future date again

# Add any paths that contain templates here, relative to this directory.
templates_path = ["templates"]

# generate autosummary even if no references
autosummary_generate = True
autosummary_generate_overwrite = True

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "templates"]

# The reST default role (used for this markup: `text`) to use for all
# documents.
default_role = "literal"

# If true, '()' will be appended to :func: etc. cross-reference text.
add_function_parentheses = False


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
# Activate the theme.
html_theme = "pydata_sphinx_theme"
html_title = f"{project} {release}"   # header and tab title without the trailing "documentation"
html_theme_options = {
    "github_url": URL,
    "show_prev_next": False,
}

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]
html_css_files = ["landing.css"]

# -- Options for extensions --------------------------------------------------
# Intersphinx

# intersphinx configuration
intersphinx_module_mapping = {
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/reference/", None),
    "matplotlib": ("https://matplotlib.org/", None),
    "pandas": ("https://pandas.pydata.org/pandas-docs/stable/", None),
    "sklearn": ("https://scikit-learn.org/stable/", None),
}

user_agent = "Mozilla/5.0 (X11; Linux x86_64; rv:25.0) Gecko/20100101 Firefox/25.0"

intersphinx_mapping = {
    "python": (f"https://docs.python.org/{sys.version_info.major}", None),
    **intersphinx_module_mapping,
}

gallery_reference_url = {
    "biosym": None,
    **{k: v[0] for k, v in intersphinx_module_mapping.items()},
}
gallery_doc_module = ("biosym",)

if USE_COMMITTED_GALLERY:
    # RTD and GitHub docs builds reuse committed gallery artefacts, so skip the
    # post-build code-link embedding step that relies on writable dbm caches.
    gallery_reference_url = {}
    gallery_doc_module = ()

# Sphinx Gallary
from sphinx_gallery.sorting import ExplicitOrder, FileNameSortKey

sphinx_gallery_conf = {
    # Four groups (examples/<group>/README.rst gives each header), each with its own page and sidebar entry.
    "examples_dirs": ["../examples"],
    "gallery_dirs": ["./auto_examples"],
    "subsection_order": ExplicitOrder(
        ["../examples/basic", "../examples/simulations_3d", "../examples/advanced", "../examples/projects"]
    ),
    "nested_sections": True,
    "within_subsection_order": FileNameSortKey,  # numeric prefixes 01_, 02_, ... define the order
    "reference_url": gallery_reference_url,
    # 'default_thumb_file': 'fig/logo.png',
    "backreferences_dir": "modules/generated/backreferences",
    "doc_module": gallery_doc_module,
    "filename_pattern": re.escape(os.sep),
    # Skip package markers, the command-line solver runner and generated results.
    "ignore_pattern": r"(?:__init__|script_walking)\.py$|[/\\]run\.py$|[/\\]_results[/\\]",
    "plot_gallery": not USE_COMMITTED_GALLERY,
    "remove_config_comments": True,
    "show_memory": True,
    "matplotlib_animations": (True, "html5"),
    # Thumbnails come from sphinx_gallery_thumbnail_number / sphinx_gallery_thumbnail_path set in each example.
}


from sphinxext.githublink import make_linkcode_resolve

linkcode_resolve = make_linkcode_resolve(
    "biosym",
    "https://github.com/biomac-group/biosym/blob/{revision}/{package}/{path}#L{lineno}",
)
