import pytest
import vaex
import pandas as pd
import numpy as np
import pyarrow as pa


def test_timedelta_methods():
    delta = np.array([187201, 1449339, 11264958, -181614], dtype='timedelta64[s]')
    df = vaex.from_arrays(delta=delta)
    pdf = pd.DataFrame({'delta': pd.Series(delta, dtype=delta.dtype)})

    assert df.delta.td.days.tolist() == pdf.delta.dt.days.tolist()
    assert df.delta.td.seconds.tolist() == pdf.delta.dt.seconds.tolist()
    assert df.delta.td.microseconds.tolist() == pdf.delta.dt.microseconds.tolist()
    assert df.delta.td.nanoseconds.tolist() == pdf.delta.dt.nanoseconds.tolist()
    assert df.delta.td.total_seconds().tolist() == pdf.delta.dt.total_seconds().tolist()


@pytest.mark.parametrize('unit', ['s', 'ms', 'us', 'ns'])
@pytest.mark.parametrize('chunked', [False, True])
def test_timedelta_methods_arrow(unit, chunked):
    delta = np.array([187201, 1449339, 'NaT', -181614], dtype=f'timedelta64[{unit}]')
    array = pa.array(delta)
    if chunked:
        array = pa.chunked_array([array[:1], array[1:]])
    df = vaex.from_arrays(delta=array)
    pdf = pd.DataFrame({'delta': pd.Series(delta, dtype=delta.dtype)})

    # the integer fields cannot hold a missing value, for NumPy columns either
    valid = ~np.isnat(delta)
    for name in ['days', 'seconds', 'microseconds', 'nanoseconds']:
        assert getattr(df.delta.td, name).values[valid].tolist() == getattr(pdf.delta.dt, name)[valid].tolist()
    np.testing.assert_array_equal(df.delta.td.total_seconds().values, pdf.delta.dt.total_seconds().values)
