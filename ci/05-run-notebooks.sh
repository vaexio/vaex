#!/bin/bash
set -x -e

export VAEX_SERVER_OVERRIDE='{"dataframe.vaex.io":"dataframe-dev.vaex.io"}'
if command -v uv >/dev/null 2>&1 && [ -z "${VIRTUAL_ENV:-}" ]; then
    uv pip install --system healpy
elif command -v uv >/dev/null 2>&1; then
    uv pip install healpy
else
    python -m pip install healpy
fi
cd docs/source

# Ensure ~/.ipython exists before parallel nbconvert processes start
python -c "import IPython.paths as p; p.get_ipython_dir()"

# Run tutorial.ipynb (longest) in parallel with the shorter guides.
# Guides stay sequential because ml_iris.ipynb and ml_titanic.ipynb both write shuffled.hdf5.
python -m nbconvert --TagRemovePreprocessor.remove_cell_tags="('skip-ci',)" --to html --execute tutorial.ipynb --ExecutePreprocessor.timeout=240 &
pid_tutorial=$!

(
    set -e
    python -m nbconvert --TagRemovePreprocessor.remove_cell_tags="('skip-ci',)" --to html --execute guides/dask.ipynb --ExecutePreprocessor.timeout=240
    python -m nbconvert --TagRemovePreprocessor.remove_cell_tags="('skip-ci',)" --to html --execute guides/graphql.ipynb --ExecutePreprocessor.timeout=240
    python -m nbconvert --TagRemovePreprocessor.remove_cell_tags="('skip-ci',)" --to html --execute guides/io.ipynb --ExecutePreprocessor.timeout=240
    python -m nbconvert --TagRemovePreprocessor.remove_cell_tags="('skip-ci',)" --to html --execute guides/ml_iris.ipynb --ExecutePreprocessor.timeout=240
    python -m nbconvert --TagRemovePreprocessor.remove_cell_tags="('skip-ci',)" --to html --execute guides/ml_titanic.ipynb --ExecutePreprocessor.timeout=240
) &
pid_guides=$!

error=false
wait "$pid_tutorial" || error=true
wait "$pid_guides" || error=true
if $error; then
    exit 1
fi
