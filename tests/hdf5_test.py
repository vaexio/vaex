from pathlib import Path

import fsspec.implementations.memory
import pytest
from dask.utils import tmpdir

import vaex
from vaex.dataframe import DataFrameLocal
from vaex.hdf5.writer import validate_column_names


DATA_PATH = Path(__file__).parent / 'data'


def test_hdf5_with_alias(tmpdir):
    df = vaex.from_dict({'X-1': [1], '#': [2]})
    path = DATA_PATH / 'with_alias.hdf5'
    df = vaex.open(str(path))
    assert df['X-1'].tolist() == [1]
    assert df['#'].tolist() == [2]


def test_validate_column_names_accepts_valid():
    # None of these need special handling and must not raise.
    validate_column_names(['x', 'y', 'X-1', '#', 'a b', 'col.with.dots'])


def test_validate_column_names_rejects_slash():
    # '/' is the HDF5 path separator; writing it silently produces an
    # unreadable file (see #1255 / #1254), so it must be rejected up front.
    with pytest.raises(ValueError, match="HDF5 path separator"):
        validate_column_names(['x', 'a/b'])


def test_validate_column_names_rejects_empty():
    with pytest.raises(ValueError, match="empty column name"):
        validate_column_names(['x', ''])


def test_export_hdf5_invalid_column_name_raises(tmpdir):
    # End-to-end: exporting a column whose name contains '/' should raise a
    # clear ValueError instead of silently writing an unopenable file (#1255).
    df = vaex.from_dict({'a/b': [1, 2, 3]})
    path = tmpdir / "invalid_name.hdf5"
    with pytest.raises(ValueError, match="invalid column name"):
        df.export_hdf5(str(path))


def test_categorical(tmpdir, df_factory):
    path = tmpdir / "with_cats.hdf5"
    s = ["aap", "noot", "mies", "mies", "aap", None]
    df: DataFrameLocal = df_factory(s=s)
    df = df.ordinal_encode("s")
    df = df._future()
    assert df.s.tolist(()) == s
    df.export(path)
    df_result = vaex.open(path)
    assert df_result.s.tolist() == s

    # make sure we also support cloud storage etc
    fs = fsspec.implementations.memory.MemoryFileSystem()
    fs.put(str(path), "with_cats.hdf5")
    df = vaex.open('with_cats.hdf5', fs=fs)
    assert df_result.s.tolist() == s
