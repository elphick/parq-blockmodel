Block Models
============

``world_id`` interoperability across block models
-------------------------------------------------

For models in the same SRS, ``world_id`` can be used as a stable join key across
multiple block models with compatible encoding metadata. Matching centroids
then share a key.

For cross-model uniqueness, keep these constraints aligned:

* same SRS,
* same ``world_id_encoding`` contract (frame, axis order, scale, and bit layout),
* sufficient encoding precision to distinguish different block centroids.

When these are true, ``world_id`` identifies a spatial location across all
participating models. Decoding returns coordinates at the encoding's
quantization precision.

Spatial merge across block models
---------------------------------

Use :meth:`parq_blockmodel.blockmodel.ParquetBlockModel.merge` to attach
persisted attributes from another model:

.. code-block:: python

    from pathlib import Path
    from parq_blockmodel import ParquetBlockModel

    merged = grades.merge(
        other=domains,
        output_path=Path("grades_with_domains.pbm"),
        how="outer",
    )

The equivalent class-style call is
``ParquetBlockModel.merge(grades, domains, Path("grades_with_domains.pbm"), how="outer")``.

``how="left"`` (the default) retains the left model's occupied cells and
geometry. ``how="outer"`` retains the union of occupied cells, with geometry
bounding their centroids. Gaps remain unoccupied, and attributes missing from
either input are null. Both modes regenerate ``block_id``, ``world_id``,
``i, j, k`` and ``x, y, z`` for every output row from the output geometry.
In particular, expanding the grid can change IDs of left-side blocks too.

Inputs must have matching CRS, block sizes and axis orientations, with origins
and corners aligned to the same world-space lattice. Rotated grids and sparse
models are supported. Encoding offsets, scales and bit allocations must agree;
duplicate keys and keys mapping to different centroids are rejected. Missing
``world_id`` columns are computed in memory without modifying either input.

Duplicate attribute names raise ``ValueError`` before data is read; rename
them before merging. Structural columns are handled automatically and are not
treated as duplicate attributes. The destination must be a new ``.pbm`` path;
inputs and existing destinations are never overwritten.

Without ``schema=``, input column definitions are copied into a merged schema,
retaining the left definition for shared structural or schema-only names.
Right-side attributes are marked nullable for a left join, and attributes from
both sides are marked nullable for an outer join, even when the current output
contains no nulls. Other columns are not automatically relaxed. The merged
schema permits extra columns so partial input schemas do not discard attributes;
nullable integer and boolean columns use compatible pandas nullable dtypes when
needed for missing values.
A supplied schema (object or YAML path) takes precedence and is
validated as supplied, including its nullability, coercion and filtering rules.
Schema errors abort the operation without publishing a destination file.

This is an in-memory operation, not a streaming join. It is unrelated to
``write(merge=True)``, which appends columns on the same geometry.
An outer merge of two empty models raises ``ValueError`` because there are no
centroids from which to determine output bounds.

Overprinting attributes
----------------------

Use :meth:`parq_blockmodel.blockmodel.ParquetBlockModel.overprint` to create a
new model with selected existing attributes replaced by values from matching
cells in another model:

.. code-block:: python

    updated = exported.overprint(
        revised, Path("updated.pbm"), columns=["depletion", "status"]
    )

The equivalent class-style call is
``ParquetBlockModel.overprint(exported, revised, Path("updated.pbm"), columns=["depletion", "status"])``.

By default all persisted attributes shared by the models are overprinted.
Requested attributes absent from the source remain unchanged; attributes absent
from the receiving model are rejected. Unmatched receiving cells and all other
columns remain unchanged, and source-only cells are not added. A null in a
matched source cell replaces the old value with null.
Replacement values must be representable in the receiving column's Arrow type;
incompatible values cause the operation to fail.

The inputs must satisfy the same grid, CRS, encoding and key compatibility
requirements as spatial merge. The receiving model's schema and constraints are
preserved and validated against the entire output, including non-nullability
and uniqueness; a violation prevents the new file from being published.
Neither input is modified. The destination must be a new ``.pbm`` path, and
publication requires filesystem hard-link support. The operation loads the
models into memory; it is not streaming.

Decode from ``pandas.DataFrame`` only
-------------------------------------

You do not need :class:`parq_blockmodel.blockmodel.ParquetBlockModel` to decode
``world_id``. A DataFrame with ``world_id`` and ``df.attrs['parq-blockmodel']`` is
enough.

.. code-block:: python

	import pandas as pd
	from parq_blockmodel.utils import get_id_encoding_params, decode_frame_coordinates

	# df has a world_id column and metadata attached in df.attrs
	meta = df.attrs["parq-blockmodel"]
	encoding = meta["world_id_encoding"]

	offset, scale, bits_per_axis = get_id_encoding_params(encoding)
	x, y, z = decode_frame_coordinates(
		df["world_id"].to_numpy(dtype="int64"),
		offset=offset,
		scale=scale,
		bits_per_axis=bits_per_axis,
	)

	decoded = df.assign(x=x, y=y, z=z)

See also: :ref:`geometry-coordinates`.

Validate block model attributes with Pandera
--------------------------------------------

Install the optional schema dependencies before using validation features:

.. code-block:: bash

    pip install "parq-blockmodel[schema]"

You can pass a schema when constructing a
:class:`parq_blockmodel.blockmodel.ParquetBlockModel`:

* ``ParquetBlockModel.from_parquet(..., schema=...)`` validates and coerces
  source chunks while writing the canonical ``.pbm`` file.
* ``ParquetBlockModel.from_dataframe(..., schema=...)`` validates and coerces
  the DataFrame before it is written.
* ``ParquetBlockModel.from_geometry(..., schema=...)`` stores a schema on an
  empty skeleton model for later reuse.

For DataFrame and CSV imports, the sibling ``.pbm`` file must not already
exist unless ``overwrite=True`` is supplied. The replacement is written and
validated before the destination is atomically replaced, so a write or
validation failure leaves any existing file intact. Without overwrite,
publication requires filesystem support for hard links and fails if another
caller creates the destination first.

The ``schema`` argument accepts either:

* a Pandera ``DataFrameSchema`` object, or
* a path to a YAML schema file.

.. code-block:: python

    from pathlib import Path

    from parq_blockmodel import ParquetBlockModel

    pbm = ParquetBlockModel.from_parquet(
        Path("orebody.parquet"),
        schema=Path("schemas/orebody.schema.yaml"),
    )

Validation can then be re-run against the canonical ``.pbm`` file at any time:

.. code-block:: python

    pbm.validate()                # validate every chunk
    pbm.validate(sample_chunks=1) # validate only the first chunk

If a schema was not stored on the instance, you can still provide one directly
to :meth:`parq_blockmodel.blockmodel.ParquetBlockModel.validate`:

.. code-block:: python

    pbm.validate(schema=Path("schemas/orebody.schema.yaml"))

YAML schema loading uses ``df_eval.utils.pandera_io_compat`` so the
``schema`` extra is the recommended installation path for both Pandera and the
YAML loader.

``ParquetBlockModel.data`` stays a raw parquet view. Use
``ParquetBlockModel.read(include_calculated=True)`` when you want a materialized
DataFrame with schema-defined and built-in calculated columns.

For a worked example of schema-backed calculated attributes, see
:doc:`07_calculated_attributes`.

Column/property convenience views
---------------------------------

To quickly distinguish storage-facing columns from block properties:

* ``pbm.persisted_columns``: columns stored in parquet
* ``pbm.position_columns``: positional/identity columns present on disk
* ``pbm.persisted_attributes``: persisted non-positional block properties
* ``pbm.calculated_columns`` / ``pbm.calculated_attributes``: calculated outputs
  available for materialization (schema ``df-eval`` + built-in geometry-derived
  columns)
* ``pbm.geometry.block_volume``: constant block volume from geometry (``dx * dy * dz``)
  used by the built-in calculated ``volume`` column when ``volume`` is not persisted

Existing ``pbm.columns`` and ``pbm.attributes`` remain supported.

Reblocking configuration guide
------------------------------

For explicit upsampling/downsampling configuration patterns, including
``upsample_config`` methods (``linear``, ``nearest``, ``mode``, ``parent``)
and downsampling ``weighted_mean`` with ``basis``, see
:doc:`06_reblocking`.
