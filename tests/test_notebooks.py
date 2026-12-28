"""
Execute the notebooks, only with PYTOF_TEST_NOTEBOOKS=1.
"""

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "tutorial").glob("0*.ipynb"))

pytestmark = pytest.mark.skipif(
    not os.environ.get("PYTOF_TEST_NOTEBOOKS"),
    reason="set PYTOF_TEST_NOTEBOOKS=1 to execute the notebooks",
)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_runs(path, monkeypatch):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    # the kernel must import this source tree, not an installed PyToF:
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    nb = nbformat.read(path, as_version=4)
    nbclient.NotebookClient(
        nb, timeout=600, resources={"metadata": {"path": str(path.parent)}}
    ).execute()


def test_accuracy_matches_shipped_tables(monkeypatch):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    # leave the figures in accuracy/images/ as they are:
    monkeypatch.setenv("ACCURACY_SAVE_FIGURES", "0")
    path = ROOT / "accuracy" / "accuracy.ipynb"
    nb = nbformat.read(path, as_version=4)
    nbclient.NotebookClient(
        nb, timeout=600, resources={"metadata": {"path": str(path.parent)}}
    ).execute()
    text = "".join(
        o.get("text", "")
        for c in nb.cells
        if c.cell_type == "code"
        for o in c.outputs
    )
    # the recomputed error table entries must equal the shipped ones
    exact = "largest relative deviation over all N, binnings, orders: 0.0e+00"
    assert text.count(exact) == 2, text[-500:]  # Simpson and trapezoid
