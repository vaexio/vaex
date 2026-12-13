import datetime
import sys

import pandas as pd
import numpy as np
import pytest

import vaex


@pytest.mark.skipif(sys.version_info[:2] < (3, 7), reason="Python 36+Pandas has no Float64Dtype")
def test_from_pandas():
    dd_dict = {
        'boolean': [True, True, False, None, True],
        'text': ['This', 'is', 'some', 'text', 'so...'],
        'text_missing': pd.Series(['Some', 'parts', None, 'missing', None], dtype='string'),
        'float': [1, 30, -2, 1.5, 0.000],
        'float_missing': [1, None, -2, 1.5, 0.000],
        'float_missing_masked': pd.Series([1, None, -2, 1.5, 0.000], dtype=pd.Float64Dtype()),
        'int_missing': pd.Series([1, None, 5, 1, 10], dtype='Int64'),
        'datetime_1': [pd.NaT, datetime.datetime(2019, 1, 1, 1, 1, 1), datetime.datetime(2019, 1, 1, 1, 1, 1), datetime.datetime(2019, 1, 1, 1, 1, 1), datetime.datetime(2019, 1, 1, 1, 1, 1)],
        'datetime_2': [pd.NaT, None, pd.NaT, pd.NaT, pd.NaT],
        'datetime_3': [pd.Timedelta(days=30.5), pd.Timedelta(hours=24), pd.Timedelta(days=30.5 * 100), pd.Timedelta(days=2), pd.Timedelta(hours=1)],
        'datetime_4': [pd.Timestamp('2001-1-1 2:2:11'), pd.Timestamp('2001-12'), pd.Timestamp('2001-10-1'), pd.Timestamp('2001-03-1 2:2:11'), pd.Timestamp('2001-1-1 2:2:11')],
        'datetime_5': [datetime.date(2010, 1, 1), datetime.date(2010, 1, 1), datetime.date(2010, 1, 1), datetime.date(2010, 1, 1), datetime.date(2010, 1, 1)],
        'datetime_6': [datetime.time(21, 1, 1), datetime.time(21, 1, 1), datetime.time(21, 1, 1), datetime.time(21, 1, 1), datetime.time(21, 1, 1)],
    }

    # Get pandas dataframe
    pandas_df = pd.DataFrame(dd_dict)
    pandas_df['datetime_7'] = pd.to_timedelta(pandas_df['datetime_2'] - pandas_df['datetime_1'])
    vaex_df = vaex.from_pandas(pandas_df)
    repr_value = repr(vaex_df)
    str_value = str(vaex_df)

    assert 'NaT' in repr_value
    assert 'NaT' in str_value
    assert '--' in repr_value
    assert '--' in str_value

    # string columns are now arrows arrays
    # assert vaex_df.text_missing.is_masked == True
    assert vaex_df.int_missing.is_masked == True
    assert vaex_df.float_missing.is_masked == False
    assert vaex_df.float_missing_masked.is_masked == True
    assert vaex_df.int_missing.tolist() == [1, None, 5, 1, 10]
    assert vaex_df.text_missing.tolist() == ['Some', 'parts', None, 'missing', None]
    assert vaex_df.float_missing.values[[0, 2, 3, 4]].tolist() == [1.0, -2.0, 1.5, 0.0]
    assert np.isnan(vaex_df.float_missing.values[1])
    assert vaex_df.float_missing_masked.tolist() == [1.0, None, -2.0, 1.5, 0.0]


def test_pandas_roundtrip_dtypes():
    pandas_df = pd.DataFrame({
        'text': ['hello', None, '', '世界'],
        'text_string': pd.Series(['a', None, 'b', 'c'], dtype='string'),
        'int_nullable': pd.Series([1, None, 3, 4], dtype='Int64'),
        'float_nullable': pd.Series([1.5, None, 3.5, 4.5], dtype='Float64'),
        'dt_us': pd.Series(pd.to_datetime([
            '2020-01-01 10:30:00',
            '2021-06-15 14:45:30',
            None,
            '2022-03-04 05:06:07',
        ])).astype('datetime64[us]'),
        'dt_ns': pd.Series(pd.to_datetime([
            '2020-01-01 10:30:00',
            '2021-06-15 14:45:30',
            None,
            '2022-03-04 05:06:07',
        ])).astype('datetime64[ns]'),
        'cat_str': pd.Categorical(['a', 'b', 'a', None]),
        'cat_int': pd.Categorical([10, 20, 10, 30]),
    })

    vaex_df = vaex.from_pandas(pandas_df)
    assert vaex_df['text'].dtype == str
    assert vaex_df['text'].tolist() == ['hello', None, '', '世界']
    assert vaex_df['text_string'].dtype == str
    assert vaex_df['text_string'].tolist() == ['a', None, 'b', 'c']
    assert vaex_df['int_nullable'].tolist() == [1, None, 3, 4]
    assert vaex_df['float_nullable'].tolist() == [1.5, None, 3.5, 4.5]
    assert vaex_df['dt_us'].dt.year.tolist()[:2] == [2020, 2021]
    assert vaex_df['dt_us'].dt.floor('H').tolist()[:2] == vaex_df['dt_us'].dt.floor('h').tolist()[:2]
    assert vaex_df['dt_ns'].dt.year.tolist()[:2] == [2020, 2021]
    assert vaex_df['cat_str'].tolist() == ['a', 'b', 'a', None]
    assert vaex_df['cat_int'].tolist() == [10, 20, 10, 30]

    roundtrip_pdf = vaex_df.to_pandas_df()
    assert roundtrip_pdf['text'].iloc[0] == 'hello'
    assert pd.isna(roundtrip_pdf['text'].iloc[1])
    assert roundtrip_pdf['text'].iloc[2] == ''
    assert roundtrip_pdf['text'].iloc[3] == '世界'
    assert roundtrip_pdf['dt_us'].dt.year.iloc[0] == 2020
    assert roundtrip_pdf['cat_str'].iloc[0] == 'a'
    assert pd.isna(roundtrip_pdf['cat_str'].iloc[3])

    # Big-endian buffers (e.g. from HDF5) must be normalized to native byte order for pandas 3
    big_endian_df = vaex.from_arrays(x=np.array([1.0, 2.0, 1.0], dtype='>f8'))
    big_endian_pdf = big_endian_df.to_pandas_df()
    assert big_endian_pdf['x'].value_counts().to_dict() == {1.0: 2, 2.0: 1}
