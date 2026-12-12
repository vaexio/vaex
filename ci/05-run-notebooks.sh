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

# Ensure ~/.ipython exists and prefetch shared datasets before parallel nbconvert processes start
python -c "import IPython.paths as p, vaex; p.get_ipython_dir(); vaex.example()"

# Each notebook runs in its own kernel and writes its own HTML output; xargs fails if any fails.
printf '%s\n' tutorial.ipynb guides/{dask,graphql,io,ml_iris,ml_titanic}.ipynb |
    xargs -n 1 -P 3 python -m nbconvert --TagRemovePreprocessor.remove_cell_tags="('skip-ci',)" \
        --to html --execute --ExecutePreprocessor.timeout=240
