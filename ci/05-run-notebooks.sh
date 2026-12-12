#!/bin/bash
set -ex

export VAEX_SERVER_OVERRIDE='{"dataframe.vaex.io":"dataframe-dev.vaex.io"}'
uv pip install healpy
python -c "import IPython.paths as p; p.get_ipython_dir()"
cd docs/source

# Each notebook has its own kernel and HTML output. xargs fails if any kernel fails.
printf '%s\n' tutorial.ipynb guides/{dask,graphql,io,ml_iris,ml_titanic}.ipynb |
    xargs -n 1 -P 3 python -m nbconvert --TagRemovePreprocessor.remove_cell_tags="('skip-ci',)" \
        --to html --execute --ExecutePreprocessor.timeout=240
