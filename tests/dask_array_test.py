from common import *
import dask
import dask.array as da

@pytest.fixture
def df():
    x = np.arange(10, dtype=np.float64)
    y = x**2
    df = vaex.from_arrays(x=x, y=y)
    df = df[['x', 'y']] # make sure we are in this order
    return df

def test_dask_array(df):
    X = np.array(df)
    Xd = df.to_dask_array(chunks=(5,1)).compute()
    assert Xd.tolist() == X.tolist()

    Xd = (df.to_dask_array(chunks=(5,1))**2).compute()
    assert Xd.tolist() == (X**2).tolist()

    # on a column
    x = df.x.to_numpy()
    xd = df['x'].to_dask_array(chunks=(5,)).compute()
    assert xd.tolist() == x.tolist()

    xd = (df['x'].to_dask_array(chunks=(5,))**2).compute()
    assert xd.tolist() == (x**2).tolist()


def test_dask_sin(df):
    X = np.array(df)
    Xdv = df.to_dask_array()
    sines = np.sin(Xdv).compute()
    assert sines[:,0].tolist() == np.sin(df.x).tolist()
    assert sines[:,1].tolist() == np.sin(df.y).tolist()

    # on a column
    x = df.x.to_numpy()
    xd = da.sin(df['x'].to_dask_array(chunks=(5,))).compute()
    assert xd.tolist() == np.sin(df.x).tolist()

def test_dask_svd(df):
    Xd = df.to_dask_array(chunks=(10,2))
    values = da.linalg.svd(Xd)
    values = dask.compute(*values)
    values = [k.tolist() for k in values]


def test_dask_array_non_numeric_raises_clear_error():
    # GH#1970: mixing a numeric and a string column used to fail with a cryptic
    # ``AttributeError: 'ValueError' object has no attribute 'numpy'``. It should
    # now raise an actionable TypeError instead.
    df = vaex.from_dict({'id': [1, 2, 1], 'letter': ['a', 'b', 'c']})
    with pytest.raises(TypeError) as excinfo:
        df.to_dask_array()
    message = str(excinfo.value)
    assert 'numeric' in message
    # the cryptic AttributeError should not leak through
    assert "has no attribute 'numpy'" not in message
