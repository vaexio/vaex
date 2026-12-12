#!/bin/bash
set -e


export VAEX_SERVER_OVERRIDE='{"dataframe.vaex.io":"dataframe-dev.vaex.io"}'
XDIST_ARGS=()
if [ "${VAEX_PYTEST_WORKERS:-auto}" != "0" ] && python -c "import xdist" 2>/dev/null; then
    XDIST_ARGS=(-n "${VAEX_PYTEST_WORKERS:-auto}" --dist worksteal)
fi
python -m pytest "${XDIST_ARGS[@]}" --pyargs --doctest-modules --timeout=1000 \
        tests \
        vaex.datatype_test \
        vaex.file \
        vaex.test.dataset::TestDataset \
        vaex.datatype \
        vaex.utils \
        vaex.struct \
        vaex.groupby
