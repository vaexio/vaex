import numpy as np
import pytest

import vaex


def scale(x, factor=1, offset=0):
    return x * factor + offset


@pytest.mark.parametrize("kwargs, expression, expected", [
    ({}, "scale(x)", [0, 1, 2]),
    ({"factor": 2}, "scale(x, factor=2)", [0, 2, 4]),
    ({"factor": 2.5, "offset": -1}, "scale(x, factor=2.5, offset=-1)", [-1, 1.5, 4]),
])
def test_keyword_arguments(kwargs, expression, expected):
    df = vaex.from_arrays(x=np.arange(3.0))
    df.add_function("scale", scale)
    df["y"] = df.func.scale(df.x, **kwargs)
    assert df.y.expand().expression == expression
    assert df.y.tolist() == expected
    assert df[df.x > 0].y.tolist() == expected[1:]


def test_keyword_argument_expression():
    df = vaex.from_arrays(x=np.arange(3.0), z=np.array([3.0, 4.0, 5.0]))
    df.add_function("scale", scale)
    assert df.func.scale(df.x, offset=df.z).tolist() == [3, 5, 7]
    assert df.func.scale(df.x, factor=df.z + 1, offset=1).tolist() == [1, 6, 13]


def test_keyword_argument_string():
    def add_suffix(s, suffix=""):
        return np.array([k + suffix for k in s.tolist()])

    df = vaex.from_arrays(s=np.array(["a", "b"]))
    df.add_function("add_suffix", add_suffix)
    assert df.func.add_suffix(df.s, suffix="_x").tolist() == ["a_x", "b_x"]
