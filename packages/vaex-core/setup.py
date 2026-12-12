from concurrent.futures import ThreadPoolExecutor
from setuptools import setup
import shutil
import sys
import os
from setuptools import Extension
from setuptools.command.build_ext import build_ext
import platform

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

dll_files = []
fast_build = os.environ.get("VAEX_FAST_BUILD", "").lower() in ("1", "true", "yes")
debug_build = os.environ.get("VAEX_BUILD_DEBUG", "").lower() in ("1", "true", "yes")
if platform.system().lower() == "windows":
    # /GL is stripped from MSVC compile_options in ParallelBuildExt to avoid ~3.5m LTCG link stalls
    extra_compile_args = ["/EHsc"]
    dll_files = ["pcre.dll", "pcrecpp.dll", "vcruntime140_1.dll"]
else:
    # TODO: maybe enable these flags for non-wheel/conda builds? ["-mtune=native", "-march=native"]
    opt_flags = ["-O1"] if fast_build else ["-O3", "-funroll-loops"]
    extra_compile_args = [
        "-std=c++17",
        *opt_flags,
        "-Werror=return-type",
        "-Wno-unused-parameter",
        "-g" if debug_build else "-g0",
    ]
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
        os.path.relpath(os.path.join(dirname, "src/hash_primitives_pot_1.cpp")),
        os.path.relpath(os.path.join(dirname, "src/hash_primitives_pot_2.cpp")),
        os.path.relpath(os.path.join(dirname, "src/hash_primitives_pot_3.cpp")),
        os.path.relpath(os.path.join(dirname, "src/hash_primitives_pot_4.cpp")),
        os.path.relpath(os.path.join(dirname, "src/hash_object.cpp")),
        # init_hash_primitives_prime is currently disabled in src/superutils.cpp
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
        os.path.relpath(os.path.join(dirname, "src/agg_first_2.cpp")),
        os.path.relpath(os.path.join(dirname, "src/agg_first_3.cpp")),
        os.path.relpath(os.path.join(dirname, "src/agg_first_4.cpp")),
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

def _source_compile_priority(src):
    name = os.path.basename(src)
    if name.startswith(("hash_primitives_pot_", "agg_first")):
        return 0
    if name in ("strings.cpp", "binner_hash.cpp", "binner_ordinal.cpp", "binners.cpp"):
        return 1
    if name.startswith("agg_"):
        return 2
    return 3


class ParallelBuildExt(build_ext):
    """Compile all extension translation units in parallel across CPU cores."""

    def build_extensions(self):
        try:
            from setuptools.modified import newer_group
        except ImportError:
            from distutils.dep_util import newer_group

        self.check_extensions_list(self.extensions)

        if self.compiler.compiler_type == "msvc":
            if not self.compiler.initialized:
                self.compiler.initialize()
            # Strip /GL (whole-program optimization) so linking avoids ~3.5m single-threaded LTCG
            # and ccache can cache MSVC object files cleanly.
            for attr in ("compile_options", "compile_options_debug"):
                flags = getattr(self.compiler, attr, None)
                if flags:
                    new_flags = [f for f in flags if f.upper() != "/GL"]
                    if fast_build:
                        new_flags = ["/Od" if f.upper() == "/O2" else f for f in new_flags]
                    setattr(self.compiler, attr, new_flags)
            for attr in ("ldflags_shared", "ldflags_shared_debug"):
                flags = getattr(self.compiler, attr, None)
                if flags:
                    setattr(self.compiler, attr, [f for f in flags if f.upper() != "/LTCG"])

        if os.environ.get("VAEX_CCACHE", "").lower() in ("1", "true", "yes"):
            ccache_exe = shutil.which("ccache")
            if ccache_exe:
                is_msvc = self.compiler.compiler_type == "msvc"

                def _wrap_cmd(cmd):
                    if ("-c" in cmd or "/c" in cmd) and os.path.basename(cmd[0]).lower() not in ("ccache", "ccache.exe"):
                        if is_msvc:
                            # Rewrite setuptools' /Tp<file>.cpp to plain <file>.cpp so ccache caches MSVC calls
                            rewritten = []
                            for arg in cmd:
                                if arg.startswith("/Tp") and arg.lower().endswith((".cpp", ".cc", ".cxx")):
                                    rewritten.append(arg[3:])
                                elif arg.startswith("/Tc") and arg.lower().endswith(".c"):
                                    rewritten.append(arg[3:])
                                else:
                                    rewritten.append(arg)
                            cmd = rewritten
                        return [ccache_exe, *cmd]
                    return cmd

                # setuptools>=82 uses compiler.call() while older setuptools/distutils uses compiler.spawn()
                for method_name in ("call", "spawn"):
                    orig = getattr(self.compiler, method_name, None)
                    if callable(orig):
                        def _make_wrapper(fn):
                            def _wrapped(cmd, *args, **kwargs):
                                return fn(_wrap_cmd(cmd), *args, **kwargs)
                            return _wrapped
                        setattr(self.compiler, method_name, _make_wrapper(orig))

        jobs = max(1, int(os.environ.get("VAEX_BUILD_JOBS") or os.cpu_count() or 1))

        compile_tasks = []
        link_specs = []
        for ext in self.extensions:
            sources = self.swig_sources(list(ext.sources), ext)
            ext_path = self.get_ext_fullpath(ext.name)
            depends = sources + ext.depends
            if not (self.force or newer_group(depends, ext_path, "newer")):
                continue

            # Resolve lazy include_dirs (e.g. get_numpy_include) on the main thread
            include_dirs = [str(d) for d in (ext.include_dirs or [])]
            macros = list(ext.define_macros or [])
            for undef in ext.undef_macros or []:
                macros.append((undef,))
            # Per-extension temp dir avoids object path collisions (e.g. string_utils.cpp)
            output_dir = os.path.join(self.build_temp, ext.name)
            expected_objs = self.compiler.object_filenames(sources, strip_dir=0, output_dir=output_dir)
            for obj in expected_objs:
                os.makedirs(os.path.dirname(obj), exist_ok=True)
            os.makedirs(os.path.dirname(ext_path), exist_ok=True)

            objects = [None] * len(sources)
            extra_args = list(ext.extra_compile_args or [])
            for idx, src in enumerate(sources):
                compile_tasks.append((
                    _source_compile_priority(src),
                    ext,
                    idx,
                    src,
                    output_dir,
                    macros,
                    include_dirs,
                    extra_args,
                    ext.depends,
                    objects,
                ))
            link_specs.append((ext, sources, ext_path, output_dir, objects))

        if not link_specs:
            return

        compile_tasks.sort(key=lambda item: item[0])

        def _compile_one(task):
            _, _, idx, src, output_dir, macros, include_dirs, extra_args, depends, objects = task
            compiled = self.compiler.compile(
                [src],
                output_dir=output_dir,
                macros=macros,
                include_dirs=include_dirs,
                debug=self.debug,
                extra_postargs=extra_args,
                depends=depends,
            )
            objects[idx] = compiled[0]

        with ThreadPoolExecutor(max_workers=min(jobs, len(compile_tasks))) as pool:
            futures = [pool.submit(_compile_one, task) for task in compile_tasks]
            for fut in futures:
                fut.result()

        def _link_one(spec):
            ext, sources, ext_path, output_dir, objects = spec
            extra_objects = list(ext.extra_objects or [])
            language = ext.language or self.compiler.detect_language(sources)
            self.compiler.link_shared_object(
                objects + extra_objects,
                ext_path,
                libraries=self.get_libraries(ext),
                library_dirs=ext.library_dirs,
                runtime_library_dirs=ext.runtime_library_dirs,
                extra_postargs=ext.extra_link_args or [],
                export_symbols=self.get_export_symbols(ext),
                debug=self.debug,
                build_temp=output_dir,
                target_lang=language,
            )

        with ThreadPoolExecutor(max_workers=min(jobs, len(link_specs))) as pool:
            futures = [pool.submit(_link_one, spec) for spec in link_specs]
            for fut in futures:
                fut.result()


setup(
    name=name + "-core",
    cmdclass={} if use_skbuild else {"build_ext": ParallelBuildExt},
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
