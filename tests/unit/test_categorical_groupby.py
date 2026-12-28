import numpy as np
import pandas as pd
import pytest

from tableone import TableOne
from tableone.tables import Tables

pytestmark = pytest.mark.filterwarnings("error::FutureWarning")


def test_groupby_int_categorical_mwe():
    """Issue #203 MWE: integer Categorical groupby with continuous and categorical variables."""
    df = pd.DataFrame(
        {
            "group": pd.Categorical([0, 0, 1, 1]),
            "age": [10.0, 20.0, 30.0, 40.0],
            "sex": ["M", "F", "M", "M"],
        }
    )

    t1 = TableOne(
        df,
        columns=["age", "sex"],
        categorical=["sex"],
        groupby="group",
        pval=True,
        smd=True,
        overall=True,
    )

    grouped = t1.tableone["Grouped by group"]
    assert list(grouped.columns) == ["Missing", "Overall", "0", "1", "SMD (0,1)", "P-Value"]
    assert grouped.columns.is_unique

    assert grouped.loc[("n", ""), "Overall"] == 4
    assert grouped.loc[("n", ""), "0"] == 2
    assert grouped.loc[("n", ""), "1"] == 2

    assert grouped.loc[("age, mean (SD)", ""), "0"] == "15.0 (7.1)"
    assert grouped.loc[("age, mean (SD)", ""), "1"] == "35.0 (7.1)"
    assert grouped.loc[("sex, n (%)", "F"), "0"] == "1 (50.0)"
    assert grouped.loc[("sex, n (%)", "M"), "1"] == "2 (100.0)"
    assert grouped.loc[("age, mean (SD)", ""), "SMD (0,1)"] != ""
    assert grouped.loc[("age, mean (SD)", ""), "P-Value"] != ""
    assert grouped.loc[("sex, n (%)", "F"), "SMD (0,1)"] != ""
    assert grouped.loc[("sex, n (%)", "F"), "P-Value"] != ""


def test_groupby_str_categorical_unordered():
    """Unordered string Categorical groupby with continuous and categorical variables."""
    df = pd.DataFrame(
        {
            "arm": pd.Categorical(["ctrl", "ctrl", "trt", "trt"], ordered=False),
            "score": [1.0, 3.0, 5.0, 7.0],
            "status": ["ok", "fail", "ok", "ok"],
        }
    )

    t1 = TableOne(
        df,
        columns=["score", "status"],
        categorical=["status"],
        groupby="arm",
    )

    grouped = t1.tableone["Grouped by arm"]
    assert list(grouped.columns) == ["Missing", "Overall", "ctrl", "trt"]
    assert grouped.loc[("n", ""), "Overall"] == 4
    assert grouped.loc[("n", ""), "ctrl"] == 2
    assert grouped.loc[("n", ""), "trt"] == 2
    assert grouped.loc[("score, mean (SD)", ""), "ctrl"] == "2.0 (1.4)"
    assert grouped.loc[("score, mean (SD)", ""), "trt"] == "6.0 (1.4)"
    assert grouped.loc[("status, n (%)", "ok"), "ctrl"] == "1 (50.0)"
    assert grouped.loc[("status, n (%)", "ok"), "trt"] == "2 (100.0)"


def test_groupby_str_categorical_ordered_smd_no_overall():
    """Ordered string Categorical groupby keeps category order with smd=True and overall=False."""
    df = pd.DataFrame(
        {
            "risk": pd.Categorical(["high", "high", "low", "low"], categories=["high", "low"], ordered=True),
            "bp": [140.0, 150.0, 110.0, 120.0],
            "smoker": ["yes", "yes", "no", "yes"],
        }
    )

    t1 = TableOne(
        df,
        columns=["bp", "smoker"],
        categorical=["smoker"],
        groupby="risk",
        smd=True,
        overall=False,
    )

    grouped = t1.tableone["Grouped by risk"]
    assert list(grouped.columns) == ["Missing", "high", "low", "SMD (high,low)"]
    assert grouped.loc[("n", ""), "high"] == 2
    assert grouped.loc[("n", ""), "low"] == 2
    assert grouped.loc[("bp, mean (SD)", ""), "SMD (high,low)"] != ""
    assert grouped.loc[("smoker, n (%)", "no"), "SMD (high,low)"] != ""


def test_groupby_unordered_categorical_unobserved_category():
    """Unobserved categories in an unordered Categorical groupby are dropped."""
    df = pd.DataFrame(
        {
            "cohort": pd.Categorical(["a", "a", "b", "b"], categories=["a", "b", "c"], ordered=False),
            "height": [160.0, 170.0, 180.0, 190.0],
            "flag": ["y", "n", "y", "y"],
        }
    )

    t1 = TableOne(
        df,
        columns=["height", "flag"],
        categorical=["flag"],
        groupby="cohort",
        pval=True,
        smd=True,
    )

    grouped = t1.tableone["Grouped by cohort"]
    assert "c" not in grouped.columns
    assert list(grouped.columns) == ["Missing", "Overall", "SMD (a,b)", "a", "b", "P-Value"]
    assert grouped.loc[("n", ""), "a"] == 2
    assert grouped.loc[("n", ""), "b"] == 2


def test_groupby_ordered_categorical_unobserved_category():
    """Unobserved categories in an ordered Categorical groupby are dropped."""
    df = pd.DataFrame(
        {
            "risk": pd.Categorical(["high", "high", "low", "low"], categories=["high", "mid", "low"], ordered=True),
            "bp": [140.0, 150.0, 110.0, 120.0],
            "smoker": ["yes", "yes", "no", "yes"],
        }
    )

    t1 = TableOne(
        df,
        columns=["bp", "smoker"],
        categorical=["smoker"],
        groupby="risk",
        pval=True,
        smd=True,
        overall=False,
    )

    grouped = t1.tableone["Grouped by risk"]
    assert "mid" not in grouped.columns
    assert list(grouped.columns) == ["Missing", "high", "low", "SMD (high,low)", "P-Value"]
    assert grouped.loc[("n", ""), "high"] == 2
    assert grouped.loc[("n", ""), "low"] == 2
    assert grouped.loc[("bp, mean (SD)", ""), "SMD (high,low)"] != ""
    assert grouped.loc[("bp, mean (SD)", ""), "P-Value"] != ""
    assert grouped.loc[("smoker, n (%)", "no"), "SMD (high,low)"] != ""
    assert grouped.loc[("smoker, n (%)", "no"), "P-Value"] != ""


def test_groupby_non_categorical_regression():
    """Plain int and str groupby columns match their Categorical equivalents."""
    base_values = {
        "age": [10.0, 20.0, 30.0, 40.0],
        "sex": ["M", "F", "M", "M"],
    }

    int_plain = pd.DataFrame({"group": [0, 0, 1, 1], **base_values})
    int_cat = pd.DataFrame({"group": pd.Categorical([0, 0, 1, 1]), **base_values})
    t1_int_plain = TableOne(
        int_plain,
        columns=["age", "sex"],
        categorical=["sex"],
        groupby="group",
        pval=True,
        smd=True,
    )
    t1_int_cat = TableOne(
        int_cat,
        columns=["age", "sex"],
        categorical=["sex"],
        groupby="group",
        pval=True,
        smd=True,
    )
    pd.testing.assert_frame_equal(t1_int_plain.tableone, t1_int_cat.tableone)

    str_plain = pd.DataFrame({"group": ["ctrl", "ctrl", "trt", "trt"], **base_values})
    str_cat = pd.DataFrame({"group": pd.Categorical(["ctrl", "ctrl", "trt", "trt"]), **base_values})
    t1_str_plain = TableOne(
        str_plain,
        columns=["age", "sex"],
        categorical=["sex"],
        groupby="group",
        pval=True,
        smd=True,
    )
    t1_str_cat = TableOne(
        str_cat,
        columns=["age", "sex"],
        categorical=["sex"],
        groupby="group",
        pval=True,
        smd=True,
    )
    pd.testing.assert_frame_equal(t1_str_plain.tableone, t1_str_cat.tableone)


def test_create_cat_table_unwraps_categorical_index():
    """Tables.create_cat_table unwraps CategoricalIndex columns while keeping int labels."""
    data = pd.DataFrame({"g": pd.Categorical([0, 0, 1, 1]), "sex": ["F", "M", "M", "M"]})
    row_index = pd.MultiIndex.from_tuples([("sex", "F"), ("sex", "M")], names=["variable", "value"])
    col_index = pd.MultiIndex.from_product([["t1_summary"], pd.CategoricalIndex([0, 1], name="g")])
    cat_describe = pd.DataFrame(
        [["1 (50.0)", "0 (0.0)"], ["1 (50.0)", "2 (100.0)"]],
        index=row_index,
        columns=col_index,
    )
    assert isinstance(cat_describe["t1_summary"].columns, pd.CategoricalIndex)

    table = Tables().create_cat_table(
        data=data,
        overall=False,
        cat_describe=cat_describe,
        categorical=["sex"],
        include_null=False,
        pval=False,
        pval_adjust=None,
        htest_table=None,
        smd=False,
        smd_table=None,
        groupby="g",
        cat_describe_all=None,
    )

    assert not isinstance(table.columns, pd.CategoricalIndex)
    assert list(table.columns) == [0, 1, "Missing"]
    assert not isinstance(table.columns[0], str)
    assert not isinstance(table.columns[1], str)


def test_unwrap_categorical_columns_edge_cases():
    """Tables._unwrap_categorical_columns handles nullable, string, empty, NaN, tuple, and plain indexes."""
    nullable_int_idx = pd.CategoricalIndex(pd.array([1, 2], dtype="Int64"), name="nullable_int")
    unwrapped_int = Tables._unwrap_categorical_columns(nullable_int_idx)
    assert not isinstance(unwrapped_int, pd.CategoricalIndex)
    assert unwrapped_int.name == "nullable_int"
    assert list(unwrapped_int) == [1, 2]

    string_dtype_idx = pd.CategoricalIndex(pd.array(["x", "y"], dtype=pd.StringDtype()), name="str_dtype")
    unwrapped_str = Tables._unwrap_categorical_columns(string_dtype_idx)
    assert not isinstance(unwrapped_str, pd.CategoricalIndex)
    assert unwrapped_str.name == "str_dtype"
    assert list(unwrapped_str) == ["x", "y"]

    empty_idx = pd.CategoricalIndex([], categories=["a", "b"], name="empty")
    unwrapped_empty = Tables._unwrap_categorical_columns(empty_idx)
    assert not isinstance(unwrapped_empty, pd.CategoricalIndex)
    assert unwrapped_empty.name == "empty"
    assert len(unwrapped_empty) == 0

    int_nan_idx = pd.CategoricalIndex([1, np.nan, 2], name="int_nan")
    unwrapped_nan = Tables._unwrap_categorical_columns(int_nan_idx)
    assert not isinstance(unwrapped_nan, pd.CategoricalIndex)
    assert unwrapped_nan.name == "int_nan"
    assert unwrapped_nan[0] == 1
    assert pd.isna(unwrapped_nan[1])
    assert unwrapped_nan[2] == 2

    tuple_idx = pd.CategoricalIndex([("a", 1), ("b", 2)], name="tuples")
    unwrapped_tuples = Tables._unwrap_categorical_columns(tuple_idx)
    assert not isinstance(unwrapped_tuples, pd.CategoricalIndex)
    assert not isinstance(unwrapped_tuples, pd.MultiIndex)
    assert unwrapped_tuples.name == "tuples"
    assert list(unwrapped_tuples) == [("a", 1), ("b", 2)]

    plain_idx = pd.Index(["a", "b"], name="plain")
    passthrough = Tables._unwrap_categorical_columns(plain_idx)
    assert passthrough is plain_idx
    assert passthrough.name == "plain"
