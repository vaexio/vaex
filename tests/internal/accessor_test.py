import vaex
import pytest


class Foo(object):
    def __init__(self, df):
        self.df = df


class Spam(object):
    def __init__(self, df):
        self.df = df


class Egg(object):
    def __init__(self, spam):
        self.spam = spam
        self.df = spam.df


@pytest.fixture(autouse=True)
def cleanup_lazy_accessors():
    yield
    for cls, attrs in (
        (vaex.dataframe.DataFrame, ("foo", "spam")),
        (vaex.expression.Expression, ("foo",)),
    ):
        for attr in attrs:
            if attr in cls.__dict__:
                delattr(cls, attr)
        if cls in vaex._lazy_accessors_map:
            for key in ("spam", "spam.egg"):
                vaex._lazy_accessors_map[cls].pop(key, None)


def test_accessor_basic():
    vaex._add_lazy_accessor('foo', lambda: Foo)
    df = vaex.example()
    assert isinstance(df.foo, Foo)
    assert df.foo is df.foo
    assert df.foo.df is df


def test_accessor_expression():
    vaex._add_lazy_accessor('foo', lambda: Foo, vaex.expression.Expression)
    df = vaex.example()
    assert isinstance(df.x.foo, Foo)
    assert df.x.foo is df.x.foo
    assert df.x.foo.df is df.x


def test_accessor_nested():
    df = vaex.example()
    vaex._add_lazy_accessor('spam.egg', lambda: Egg)
    with pytest.raises(expected_exception=AttributeError):
        a = df.spam
    vaex._add_lazy_accessor('spam.egg.foo', lambda: Foo)
    with pytest.raises(expected_exception=AttributeError):
        a = df.spam
    vaex._add_lazy_accessor('spam', lambda: Spam)
    assert df.spam is df.spam
    assert df.spam.df is df
    assert isinstance(df.spam, Spam)

    assert df.spam.egg is df.spam.egg
    assert df.spam.egg.spam is df.spam
    assert isinstance(df.spam.egg, Egg)

    assert df.spam.egg.foo is df.spam.egg.foo
    assert df.spam.egg.foo.df is df.spam.egg  # abuse of foo
    assert isinstance(df.spam.egg.foo, Foo)
