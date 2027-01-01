# Configuration file for the Sphinx documentation builder.

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here.
#
import sys

sys.path.insert(0, "../../src")


# -- Project information -----------------------------------------------------

project = "impurityModel"
copyright = "2020-2026, Johan Schott, Johan Jönsson"  # noqa: A001
author = "Johan Schott, Johan Jönsson"


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.napoleon",
    "sphinx.ext.autodoc",
    "sphinx_autodoc_typehints",
    "myst_parser",
]

# Dollar-delimited math ($...$ / $$...$$) in MyST Markdown pages
# (doc/greens_function_theory.md); rendered by MathJax.
myst_enable_extensions = ["dollarmath"]
# Anchors for headings, so that links such as h0_file_format.md#scope work here as they do on GitHub.
myst_heading_anchors = 3

# Optional external packages used only by the build_h0 script (the `rspt` extra
# and the local pyRSPthon project); mock them so autodoc can import the module.
autodoc_mock_imports = ["rspt2spectra", "pyRSPthon"]

source_suffix = [".rst", ".md"]

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
# "plans" holds internal working plans/design notes, not manual content.
exclude_patterns = ["sphinx/generated_doc", "plans", "README.md", "Thumbs.db", ".DS_Store", ".pytest_cache"]


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "sphinx_rtd_theme"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
