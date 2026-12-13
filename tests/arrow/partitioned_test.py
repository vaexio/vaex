from pathlib import Path
import shutil
import glob

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.dataset

import vaex


path = Path(__file__).parent.parent
data_path = path / 'data'


countries = ['US', 'US', 'NL', 'FR', 'NL', 'NL']
years = [2020, 2021, 2020, 2020, 2019, 2020]
values = [1, 2, 3, 4, 5, 6]
table = pa.table({
    'country': countries,
    'year': years,
    'value': values,
})


def test_partitioning_basics_hive(tmp_path):
    hive_path = tmp_path / 'parquet_dataset_partitioned_hive'

    pq.write_to_dataset(table, hive_path, partition_cols=['year', 'country'])
    ds = pa.dataset.dataset(hive_path, partitioning="hive")  #, format="parquet", )
    # import pdb; pdb.set_trace()
    df = vaex.open(hive_path, partitioning="hive")
    # import pdb; pdb.set_trace()
    assert set(df.value.tolist()) == set(values)
    assert set(df.year.tolist()) == set(years)
    assert set(df.country.tolist()) == set(countries)


def test_partitioning_write_parquet(tmp_path):
    out_path = tmp_path / 'parquet_dataset_partitioned_vaex'
    df = vaex.from_arrow_table(table)
    df.export_partitioned(out_path, ['country', 'year'])
    df = vaex.open(out_path, partitioning="hive")
    assert len(glob.glob(str(out_path / '*/*/*.parquet'))) == 5  # 5 unique values
    assert len(glob.glob(str(out_path / 'country=US/year=2020/*.parquet'))) == 1
    assert len(glob.glob(str(out_path / 'country=NL/year=2020/*.parquet'))) == 1
    # import pdb; pdb.set_trace()
    assert set(df.value.tolist()) == set(values)
    assert set(df.year.tolist()) == set(years)
    assert set(df.country.tolist()) == set(countries)


def test_partitioning_write_hdf5(tmp_path):
    out_path = tmp_path / 'parquet_dataset_partitioned_vaex_my_choice'
    df = vaex.from_arrow_table(table)
    df.export_partitioned(out_path / '{subdir}/{i}.hdf5', ['country'])
    assert len(glob.glob(str(out_path / '*/*.hdf5'))) == 3  # 3 unique values
    assert len(glob.glob(str(out_path / 'country=US/[012].hdf5'))) == 1
    assert len(glob.glob(str(out_path / 'country=NL/[012].hdf5'))) == 1
    assert len(glob.glob(str(out_path / 'country=FR/[012].hdf5'))) == 1


def test_partitioning_write_directory(tmp_path):
    dir1 = tmp_path / 'parquet_dataset_partitioned_directory1'
    dir2 = tmp_path / 'parquet_dataset_partitioned_directory2'

    partitioning = pa.dataset.partitioning(
        pa.schema([("country", pa.string())])
    )

    df = vaex.from_arrow_table(table)
    df.export_partitioned(dir1, ['country'], directory_format='{value}')
    assert len(glob.glob(str(dir1 / '*/*.parquet'))) == 3  # 3 unique values
    assert len(glob.glob(str(dir1 / 'US/*.parquet'))) == 1
    assert len(glob.glob(str(dir1 / 'NL/*.parquet'))) == 1
    assert len(glob.glob(str(dir1 / 'FR/*.parquet'))) == 1

    assert set(df.value.tolist()) == set(values)
    assert set(df.year.tolist()) == set(years)
    assert set(df.country.tolist()) == set(countries)


    # now with 2 keys
    partitioning = pa.dataset.partitioning(
        pa.schema([("year", pa.int64()), ("country", pa.string())])
    )
    df.export_partitioned(dir2, ['year', 'country'], directory_format='{value}')
    assert len(glob.glob(str(dir2 / '*/*/*.parquet'))) == 5  # 5 unique values
    assert len(glob.glob(str(dir2 / '2020/US/*.parquet'))) == 1
    assert len(glob.glob(str(dir2 / '2020/NL/*.parquet'))) == 1

    df = vaex.open(dir2, partitioning=partitioning)
    assert set(df.value.tolist()) == set(values)
    assert set(df.year.tolist()) == set(years)
    assert set(df.country.tolist()) == set(countries)
