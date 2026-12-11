import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creditrisk.data import ID_COL  # noqa: E402
from creditrisk.model import train  # noqa: E402
from creditrisk.tools import CreditTools  # noqa: E402


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """A small model trained on synthetic data (fast, nothing written to models/)."""
    missing = tmp_path_factory.mktemp("d") / "no_such_file.csv"  # forces synthetic data
    model, test = train(raw_path=missing, synthetic_rows=6000, save=False)
    return model, test.set_index(ID_COL, drop=False)


@pytest.fixture(scope="session")
def tools(trained):
    model, test = trained
    return CreditTools(model, test)
