import os
import platform
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import wraps

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

use_skbuild = len(os.environ.get("VAEX_BUILD_SKBUILD", "")) > 0

if use_skbuild:
    from skbuild import setup
    import skbuild.command.build_ext

on_rtd = os.environ.get("READTHEDOCS", None) == "True"

dirname = os.path.dirname(__file__)
# load the version by exec'ing the file: SourceFileLoader().load_module() is
# deprecated in cpython 3.14 (still present, but emits a DeprecationWarning)
_version_ns: dict = {}
with open(os.path.join(dirname, "vaex", "core", "_version.py")) as f:
    exec(f.read(), _version_ns)

name = "vaex"
author = "Maarten A. Breddels"
author_email = "maartenbreddels@gmail.com"
license = "MIT"
version = _version_ns["__version__"]
url = "https://www.github.com/maartenbreddels/vaex"
setup_requires = ["numpy~=2.0"]  # see vaex-core pyproject.toml
install_requires_core = [
    "aplus",
    "blake3",
    "cloudpickle",
    "dask!=2022.4.0,<2024.9",  # fingerprinting in no longer deterministic as of 2024.9.0
    "filelock",
    "frozendict!=2.2.0",
    "future",
    "nest_asyncio>=1.3.3;python_version<'3.14'",  # 1.6.0 breaks asyncio.timeout() inside nested asyncio.run on 3.14
    "nest-asyncio2>=1.7.4;python_version>='3.14'",  # maintained fork, same API (module nest_asyncio2)
    "numpy>=1.19.3,<3",  # 1.19.3 is the first version with 3.9 wheels
    # pandas 2.3.3 is the newest <3 release: no cp315 wheel, and its sdist
    # segfaults on CPython 3.15 in the np_datetime C extension; pandas 3.1.0
    # is the first pandas release shipping cp315 wheels
    "pandas>=1.0,<3;python_version<'3.15'",
    "pandas>=3.1,<4;python_version>='3.15'",
    "pyarrow>=5.0.0",
    # pyarrow 21.0.0 has a windows-only compute.fill_null bug -- https://github.com/apache/arrow/issues/47234
    "pyarrow!=21.0.0;platform_system=='Windows'",
    "pydantic>=1.8.0",
    "pyyaml",
    "rich",
    "six",
    "tabulate>=0.8.3",
]
extras_require_core = {
    "all": [
        "aplus",
        "diskcache",
        "fsspec",
        "gcsfs>=0.6.2",
        "graphviz",
        "h5py",
        "httpx",
        "ipyvolume",
        "psutil",
        "s3fs>=2024",
    ],
}

if "MACOSX_DEPLOYMENT_TARGET" not in os.environ:
    os.environ["MACOSX_DEPLOYMENT_TARGET"] = "10.9"

extra_dev_options = []
# MB: I like these options during development, the second if for ccache
# extra_dev_options = ['-fmax-errors=4', '-fdiagnostics-color', '-pedantic-errors']


class get_numpy_include(object):
    """Helper class to determine the numpy include path
    The purpose of this class is to postpone importing numpy
    until it is actually installed, so that the ``get_include()``
    method can be invoked."""

    def __init__(self):
        pass

    def __str__(self):
        import numpy as np

        return np.get_include()


class get_pybind_include(object):
    """Helper class to determine the pybind11 include path
    The purpose of this class is to postpone importing pybind11
    until it is actually installed, so that the ``get_include()``
    method can be invoked."""

    def __init__(self, user=False):
        self.user = user

    def __str__(self):
        # this trick does not work anymore it seems, we now just vendor it
        # import pybind11
        # return pybind11.get_include(self.user)
        return "vendor/pybind11/include"


USE_ABSL = False
USE_TSL = True

define_macros = [("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")]
np_define_macros = [("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")]
if USE_ABSL:
    define_macros += [("VAEX_USE_ABSL", None)]
if USE_TSL:
    define_macros += [("VAEX_USE_TSL", None)]

# Only PR checks opt in. Keep optimized wheels for release and scheduled builds.
fast_build = os.environ.get("VAEX_FAST_BUILD") == "1"


build_jobs = int(os.environ.get("VAEX_BUILD_JOBS", "1"))


def cached_command(run, ccache):
    @wraps(run)
    def wrapped(cmd, *args, **kwargs):
        if cmd[0] != ccache and ("-c" in cmd or "/c" in cmd):
            # ccache needs the MSVC C++ input as a separate path.
            cmd = [ccache, *(arg[3:] if arg.startswith("/Tp") and arg.endswith(".cpp") else arg for arg in cmd)]
        return run(cmd, *args, **kwargs)

    return wrapped


class ParallelBuildExt(build_ext):
    def build_extensions(self):
        # setuptools -j parallelizes extensions, but superagg alone has 13 sources.
        # Keep extensions serial because they share string_utils.cpp's object path.
        compiler = self.compiler
        if compiler.compiler_type == "msvc":
            compiler.initialize()
        if os.environ.get("VAEX_CCACHE") == "1":
            ccache = shutil.which("ccache")
            if ccache:
                # Newer setuptools uses call(), older versions use spawn().
                for name in ("call", "spawn"):
                    run = getattr(compiler, name, None)
                    if run:
                        setattr(compiler, name, cached_command(run, ccache))
        compile_sources = compiler.compile

        def parallel_compile(sources, *args, **kwargs):
            def compile_one(source):
                return compile_sources([source], *args, **kwargs)

            with ThreadPoolExecutor(max_workers=build_jobs) as pool:
                return [obj for objects in pool.map(compile_one, sources) for obj in objects]

        compiler.compile = parallel_compile
        try:
            super().build_extensions()
        finally:
            compiler.compile = compile_sources


dll_files = []
if platform.system().lower() == "windows":
    extra_compile_args = ["/EHsc"]
    if fast_build:
        extra_compile_args += ["/Od", "/GL-", "/bigobj"]
    dll_files = ["pcre.dll", "pcrecpp.dll", "vcruntime140_1.dll"]
else:
    # TODO: maybe enable these flags for non-wheel/conda builds? ["-mtune=native", "-march=native"]
    extra_compile_args = [
        "-std=c++17",
        "-Werror=return-type",
        "-Wno-unused-parameter",
    ]
    extra_compile_args += ["-O0", "-g0"] if fast_build else ["-O3", "-funroll-loops", "-g"]
    extra_compile_args += extra_dev_options
    if os.environ.get("CI"):
        # this makes sure we catch error in using pybind11, see https://github.com/vaexio/vaex/issues/2439
        extra_compile_args += ["-UNDEBUG"]
    else:
        extra_compile_args += ["-DNDEBUG"]
if sys.platform == "darwin":
    extra_compile_args.append("-mmacosx-version-min=10.9")
    extra_compile_args.append("-Wno-enum-constexpr-conversion")


# on windows (Conda-forge builds), the dirname is an absolute path
extension_vaexfast = Extension(
    "vaex.vaexfast",
    [os.path.relpath(os.path.join(dirname, "src/vaexfast.cpp"))],
    include_dirs=[get_numpy_include()],
    extra_compile_args=extra_compile_args,
    define_macros=np_define_macros,
)
extension_strings = Extension(
    "vaex.superstrings",
    [
        os.path.relpath(os.path.join(dirname, "src/strings.cpp")),
        os.path.relpath(os.path.join(dirname, "src/string_utils.cpp")),
    ],
    include_dirs=[
        get_numpy_include(),
        get_pybind_include(),
        get_pybind_include(user=True),
        "vendor/string-view-lite/include",
        "vendor/boost",
        os.path.join(sys.prefix, "include"),
        os.path.join(sys.prefix, "Library", "include"),  # windows
        os.path.join(
            dirname, "vendor", "pcre", "Library", "include"
        ),  # windows pcre from conda-forge
    ],
    library_dirs=[
        os.path.join(sys.prefix, "lib"),
        os.path.join(sys.prefix, "Library", "lib"),  # windows
        os.path.join(
            dirname, "vendor", "pcre", "Library", "lib"
        ),  # windows pcre from conda-forge
    ],
    extra_compile_args=extra_compile_args,
    libraries=["pcre", "pcrecpp"],
    define_macros=np_define_macros,
)
extension_superutils = Extension(
    "vaex.superutils",
    [
        os.path.relpath(os.path.join(dirname, "src/hash_string.cpp")),
        os.path.relpath(os.path.join(dirname, "src/hash_primitives_pot.cpp")),
        os.path.relpath(os.path.join(dirname, "src/hash_object.cpp")),
        os.path.relpath(os.path.join(dirname, "src/superutils.cpp")),
        os.path.relpath(os.path.join(dirname, "src/string_utils.cpp")),
    ]
    + (
        [
            os.path.relpath(
                os.path.join(
                    dirname, "vendor/abseil-cpp/absl/container/internal/raw_hash_set.cc"
                )
            )
        ]
        if USE_ABSL
        else []
    ),
    include_dirs=[
        get_numpy_include(),
        get_pybind_include(),
        get_pybind_include(user=True),
        "vendor/abseil-cpp",
        "vendor/flat_hash_map",
        "vendor/sparse-map/include",
        "vendor/hopscotch-map/include",
        "vendor/string-view-lite/include",
    ],
    extra_compile_args=extra_compile_args,
    define_macros=define_macros,
)

extension_superagg = Extension(
    "vaex.superagg",
    [
        os.path.relpath(os.path.join(dirname, "src/agg_nunique_string.cpp")),
        os.path.relpath(os.path.join(dirname, "src/agg_minmax.cpp")),
        os.path.relpath(os.path.join(dirname, "src/agg_nunique.cpp")),
        os.path.relpath(os.path.join(dirname, "src/agg_sum.cpp")),
        os.path.relpath(os.path.join(dirname, "src/agg_first.cpp")),
        os.path.relpath(os.path.join(dirname, "src/agg_list.cpp")),
        os.path.relpath(os.path.join(dirname, "src/agg_count.cpp")),
        os.path.relpath(os.path.join(dirname, "src/agg.cpp")),
        os.path.relpath(os.path.join(dirname, "src/binner_combined.cpp")),
        os.path.relpath(os.path.join(dirname, "src/binner_ordinal.cpp")),
        os.path.relpath(os.path.join(dirname, "src/binner_hash.cpp")),
        os.path.relpath(os.path.join(dirname, "src/binners.cpp")),
        os.path.relpath(os.path.join(dirname, "src/string_utils.cpp")),
    ],
    include_dirs=[
        get_numpy_include(),
        get_pybind_include(),
        get_pybind_include(user=True),
        "vendor/flat_hash_map",
        "vendor/sparse-map/include",
        "vendor/hopscotch-map/include",
        "vendor/string-view-lite/include",
    ],
    extra_compile_args=extra_compile_args,
    define_macros=define_macros,
)

setup(
    name=name + "-core",
    cmdclass={"build_ext": ParallelBuildExt} if build_jobs > 1 and not use_skbuild else {},
    version=version,
    description="Core of vaex",
    long_description="Core of vaex",
    long_description_content_type="text/markdown",
    url=url,
    author=author,
    author_email=author_email,
    setup_requires=setup_requires,
    install_requires=install_requires_core,
    license=license,
    package_data={
        "vaex": dll_files
        + ["test/files/*.fits", "test/files/*.vot", "test/files/*.hdf5"]
    },
    packages=[
        "vaex",
        "vaex.arrow",
        "vaex.core",
        "vaex.file",
        "vaex.test",
        "vaex.ext",
        "vaex.misc",
        "vaex.datasets",
    ],
    include_package_data=True,
    ext_modules=(
        [extension_vaexfast]
        if on_rtd
        else [
            extension_vaexfast,
            extension_strings,
            extension_superutils,
            extension_superagg,
        ]
    )
    if not use_skbuild
    else [],
    zip_safe=False,
    # 3.9 is the oldest python version that the new numpy build system supports
    # ref https://github.com/scipy/oldest-supported-numpy/pull/86
    # numpy 2.1+ is needed for cpython 3.13, 2.3.x for 3.14; ~=2.0 lets the build
    # resolver pick a compatible numpy per interpreter
    python_requires=">=3.9,<3.16",
    classifiers=[
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
        "Programming Language :: Python :: 3.15",
    ],
    extras_require=extras_require_core,
    entry_points={
        "console_scripts": ["vaex = vaex.__main__:main"],
        "gui_scripts": [
            "vaexgui = vaex.__main__:main"
        ],  # sometimes in osx, you need to run with this
        "vaex.dataframe.accessor": [
            "geo = vaex.geo:DataFrameAccessorGeo",
            "struct = vaex.struct:DataFrameAccessorStruct",
        ],
        "vaex.dataset.opener": [
            "csv = vaex.csv:DatasetCsvLazy",
            "arrow = vaex.arrow.opener:ArrowOpener",
            "parquet = vaex.arrow.opener:ParquetOpener",
            "feather = vaex.arrow.opener:FeatherOpener",
        ],
        "vaex.memory.tracker": ["default = vaex.memory:MemoryTracker"],
        "vaex.progressbar": [
            "vaex = vaex.progress:simple",
            "simple = vaex.progress:simple",
            "widget = vaex.progress:widget",
            "rich = vaex.progress:rich",
        ],
        "vaex.file.scheme": [
            "s3 = vaex.file.s3",
            "fsspec+s3 = vaex.file.s3fs",
            "arrow+s3 = vaex.file.s3arrow",
            "gs = vaex.file.gcs",
            "fsspec+gs = vaex.file.gcs",
        ],
    },
)
