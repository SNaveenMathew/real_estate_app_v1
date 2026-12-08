"""The shared json_safe must preserve each reader/loader's historical output.

The helper's default deliberately nulls non-finite floats, but upload previews,
bike attributes and TIGER properties predate that rule: previews and bike rows
kept ±inf, and TIGER stringified native Python scalars while keeping numpy values
typed. These tests pin those call-site encodings so a future cleanup cannot
silently change the JSON the API and loaders emit.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from db.common import json_safe
from services import dataset_readers as readers
from services.loaders import bike, tiger


def test_the_default_helper_still_nulls_non_finite_floats():
    assert json_safe(float("inf")) is None
    assert json_safe(float("-inf")) is None
    assert json_safe(float("nan")) is None


def test_upload_previews_keep_infinities_and_null_nan():
    df = pd.DataFrame({"v": [1.0, float("inf"), float("-inf"), float("nan")]})
    values = [row["v"] for row in readers.preview_records(df)]
    assert values[0] == 1.0
    assert values[1] == float("inf")
    assert values[2] == float("-inf")
    assert values[3] is None


def test_bike_attributes_keep_infinities_and_convert_numpy_scalars():
    assert bike._json_safe_value(float("inf")) == float("inf")
    assert bike._json_safe_value(float("nan")) is None
    assert bike._json_safe_value(np.int64(4)) == 4
    assert bike._json_safe_value(np.float64("inf")) == float("inf")
    assert bike._json_safe_value(pd.Timestamp("2020-01-02")) == "2020-01-02 00:00:00"
    assert bike._json_safe_value(pd.NaT) is None


def test_tiger_properties_keep_native_scalars_as_text_and_numpy_values_typed():
    assert tiger._json_value(5) == "5"
    assert tiger._json_value(3.5) == "3.5"
    assert tiger._json_value(True) == "True"
    assert tiger._json_value(float("inf")) == "inf"
    assert tiger._json_value(np.int64(5)) == 5
    assert tiger._json_value(np.float64(3.5)) == 3.5
    assert tiger._json_value(np.float64("inf")) == float("inf")
    assert tiger._json_value(np.float64("nan")) is None
    assert tiger._json_value(pd.NA) is None
    assert tiger._json_value(pd.NaT) == "NaT"
    assert tiger._json_value(pd.Timestamp("2020-01-02")) == "2020-01-02T00:00:00"


def test_tiger_properties_json_keeps_the_old_types():
    class FakeGeoFrame:
        geometry = SimpleNamespace(name="geometry")

        def drop(self, columns):
            assert columns == ["geometry"]
            return self

        def to_dict(self, orient):
            assert orient == "records"
            return [{"POP": 5, "RATE": np.float64(0.5), "NAME": "x"}]

    props = tiger._properties(FakeGeoFrame())[0]
    assert json.loads(props) == {"POP": "5", "RATE": 0.5, "NAME": "x"}
