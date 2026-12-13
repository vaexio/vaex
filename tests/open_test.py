from concurrent.futures import ThreadPoolExecutor
import glob
import shutil
import tempfile
import os
import pytest
import sys

import vaex

path = os.path.dirname(__file__)

if sys.platform.startswith("win"):
    pytest.skip("skipping windows, since it has issues re-opening files", allow_module_level=True)

csv2 = os.path.join(path, 'data', 'small2.csv')
csv3 = os.path.join(path, 'data', 'small2.csv')
h51 = os.path.join(path, 'data', 'small2.csv.hdf5')
h52 = os.path.join(path, 'data', 'small3.csv.hdf5')
target_path = os.path.join(path, 'data', 'output')


def test_open_convert_kwargs(tmp_path):
    local_csv2 = str(tmp_path / 'smæll2.csv')
    shutil.copy(os.path.join(path, 'data', 'smæll2.csv'), local_csv2)
    df = vaex.open(local_csv2, convert=True)
    assert df.x.dtype == 'integer'
    mtime = os.path.getmtime(local_csv2 + ".hdf5")
    # calling it a second time should reuse the hdf5 file
    df = vaex.open(local_csv2, convert=True)
    assert mtime == os.path.getmtime(local_csv2 + ".hdf5")

    # different argument should result in new conversion
    import pyarrow.csv
    read_options = pyarrow.csv.ReadOptions(use_threads=False, encoding="utf8")
    parse_options = pyarrow.csv.ParseOptions()
    df = vaex.open(local_csv2, convert=True, convert_options=pyarrow.csv.ConvertOptions(column_types={'x': 'float64'}), read_options=read_options, parse_options=parse_options)
    assert mtime != os.path.getmtime(local_csv2 + ".hdf5")
    assert df.x.dtype == 'float64'


def test_open_convert_non_hdf5(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    local_csv2 = str(tmp_path / 'smæll2.csv')
    shutil.copy(os.path.join(path, 'data', 'smæll2.csv'), local_csv2)
    df = vaex.open(local_csv2, convert='smæll2.parquet')


def test_open_convert_multithreaded(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    local_csv2 = str(tmp_path / 'small2.csv')
    shutil.copy(csv2, local_csv2)
    def do(i):
        df = vaex.open(local_csv2, convert='smæll2.hdf5')
        df = vaex.open(local_csv2, convert='smæll2.parquet')
        df = vaex.open(local_csv2, convert='smæll2.arrow')
    for i in range(10):
        with ThreadPoolExecutor(4) as tpe:
            values = list(tpe.map(do, range(5)))
            assert values == [None] * 5
        for ext in ['hdf5', 'parquet', 'arrow']:
            os.remove(os.path.join(f'smæll2.{ext}'))


def test_open_convert_explicit_path(tmp_path):
    # explicit path, also a truthy
    local_csv2 = str(tmp_path / 'small2.csv')
    shutil.copy(csv2, local_csv2)
    out_dir = tmp_path / 'output'
    out_dir.mkdir(exist_ok=True)
    target = str(out_dir / 'small2_via_chunks.hdf5')
    vaex.open(local_csv2, convert=target, chunk_size=1)
    assert os.path.exists(target)


def test_open(tmp_path):
    with pytest.raises(IOError):
        vaex.open('doesnotexist')

    local_csv2 = str(tmp_path / 'small2.csv')
    local_csv3 = str(tmp_path / 'small3.csv')
    shutil.copy(os.path.join(path, 'data', 'small2.csv'), local_csv2)
    shutil.copy(os.path.join(path, 'data', 'small3.csv'), local_csv3)
    local_h51 = str(tmp_path / 'small2.csv.hdf5')
    local_h52 = str(tmp_path / 'small3.csv.hdf5')
    local_target_path = str(tmp_path / 'output')

    target = local_h51
    vaex.open(local_csv2, convert=True)
    assert os.path.exists(target)
    _cleanup_generated_files(tmp_path)

    # convert and open several CSVs
    target = str(tmp_path / 'small2.csv_and_1_more.hdf5')
    vaex.open(str(tmp_path / 'small*.csv'), convert=True)
    assert os.path.exists(target)
    assert os.path.exists(local_h51)
    assert os.path.exists(local_h52)
    vaex.open(str(tmp_path / 'small?.csv.hdf5'))
    _cleanup_generated_files(tmp_path)

    # convert and open several "big" CSVs
    vaex.open(str(tmp_path / 'small*.csv'), convert=True)
    assert os.path.exists(target)
    _cleanup_generated_files(tmp_path)

    # convert can also be a path
    target = os.path.join(local_target_path, 'convert.hdf5')
    os.makedirs(local_target_path, exist_ok=True)
    vaex.open(str(tmp_path / 'small*.csv'), convert=target)
    assert os.path.exists(target)
    assert os.path.exists(local_h51)
    assert os.path.exists(local_h52)
    vaex.open(str(tmp_path / 'small?.csv.hdf5'))
    _cleanup_generated_files(tmp_path)

    target = os.path.join(local_target_path, 'custom.hdf5')
    vaex.open(str(tmp_path / 'small*.csv'), convert=target)
    assert os.path.exists(local_h51)
    assert os.path.exists(local_h52)
    assert os.path.exists(target)
    _cleanup_generated_files(tmp_path)

    # be nice to users when converting from unsupported format
    with tempfile.NamedTemporaryFile(suffix='.json') as in_f:
        in_f.write(b'[]')
        in_f.flush()
        with pytest.raises(IOError) as exc:
            vaex.open(in_f.name, convert=target)
        assert 'Cannot open' in str(exc.value)
    assert not os.path.exists(target)


def test_open_list():
    df2 = vaex.open(csv2)
    df3 = vaex.open(csv3)
    df = vaex.open([csv2, csv3])
    assert df.x.tolist() == (df2.x.tolist() + df3.x.tolist())


def test_open_nonstandard_extension(tmpdir):
    df = vaex.from_scalars(x=1, s='Hello')
    df.export_hdf5(tmpdir / 'this_is_hdf5.xyz')
    df = vaex.open(tmpdir / 'this_is_hdf5.xyz')
    assert df.x.tolist() == [1]
    assert df.s.tolist() == ['Hello']


def test_open_export_hdf5_groups(tmpdir):
    df1 = vaex.from_arrays(s=['Groningen', 'Ohrid'])
    df2 = vaex.from_arrays(z=[10, -10])
    df3 = vaex.from_arrays(first_name=['Reggie', 'Michael'], last_name=['Miller', 'Jordan'])

    df1.export_hdf5(tmpdir / 'hdf5_with_groups.hdf5', mode='a', group='my/table/cities')
    df2.export_hdf5(tmpdir / 'hdf5_with_groups.hdf5', mode='a', group='my/table/coords')
    df3.export_hdf5(tmpdir / 'hdf5_with_groups.hdf5', mode='a', group='my/table/players')

    df1_open = vaex.open(tmpdir / 'hdf5_with_groups.hdf5', group='my/table/cities')
    assert df1_open.s.tolist() == ['Groningen', 'Ohrid']
    df2_open = vaex.open(tmpdir / 'hdf5_with_groups.hdf5', group='my/table/coords')
    assert df2_open.z.tolist() == [10, -10]
    df3_open = vaex.open(tmpdir / 'hdf5_with_groups.hdf5', group='my/table/players')
    assert df3_open.first_name.tolist() == ['Reggie', 'Michael']
    assert df3_open.last_name.tolist() == ['Miller', 'Jordan']


def _cleanup_generated_files(directory):
    for hdf5_file in glob.glob(os.path.join(directory, '*.yaml')):
        os.remove(hdf5_file)
    for hdf5_file in glob.glob(os.path.join(directory, 'output', '*.yaml')):
        os.remove(hdf5_file)
    for hdf5_file in glob.glob(os.path.join(directory, 's*.hdf5')):
        os.remove(hdf5_file)
    for hdf5_file in glob.glob(os.path.join(directory, 'output', '*.hdf5')):
        os.remove(hdf5_file)
