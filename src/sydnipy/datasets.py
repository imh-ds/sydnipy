"""Bundled example datasets."""

from __future__ import annotations

from importlib import resources

import pandas as pd


def load_grit() -> pd.DataFrame:
    """Load the bundled ``grit`` example dataset (500 rows × 63 columns).

    Contains Big 5 personality items (``e1``–``e10``, ``n1``–``n10``,
    ``a1``–``a10``, ``c1``–``c10``, ``o1``–``o10``) and Grit Scale items
    (``gs1``–``gs12``) scored 1–5, plus respondent ``id``. Includes missing
    values; drop or impute incomplete rows before calling ``sydni()``.
    """
    data_file = resources.files("sydnipy").joinpath("data/grit.csv")
    with resources.as_file(data_file) as path:
        return pd.read_csv(path)
