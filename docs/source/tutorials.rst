.. _tutorials:

Tutorials
=========

Combining filters
-----------------

Use ``&`` (and), ``|`` (or), and ``~`` (not) to combine Vaex expressions
element by element. Put parentheses around each comparison. Python's
``and``, ``or``, and ``not`` try to evaluate an entire expression as a single
truth value.

.. code-block:: python

    import vaex

    df = vaex.from_arrays(x=[-1, 1, 2], y=[4, 3, 7])
    selected = df[(df.x > 0) & (df.y < 5)]
    assert selected.x.tolist() == [1]

.. toctree::
    :maxdepth: 3

    tutorial.ipynb
    tutorial_ml.ipynb
    tutorial_jupyter.ipynb
