"""Operations on persisted block models."""

from __future__ import annotations

import copy
import math
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from parq_blockmodel.geometry import LocalGeometry
from parq_blockmodel.io.ingest_writer import IngestWriter
from parq_blockmodel.utils.spatial_encoding import encode_world_coordinates, get_world_id_encoding_params

if TYPE_CHECKING:
    from pandera import DataFrameSchema
    from parq_blockmodel.blockmodel import ParquetBlockModel

_BlockModel = TypeVar("_BlockModel", bound="ParquetBlockModel")


def merge_blockmodels(
    cls: type[_BlockModel],
    left: ParquetBlockModel,
    right: ParquetBlockModel,
    output_path: Path,
    how: Literal["left", "outer"] = "left",
    schema: Path | DataFrameSchema | None = None,
    compression: Any = "fast",
) -> _BlockModel:
    """Merge two compatible block models into a new canonical model."""
    if how not in {"left", "outer"}:
        raise ValueError(f"how must be 'left' or 'outer', got {how!r}")
    output_path = Path(output_path)
    if output_path.suffix != ".pbm":
        raise ValueError("output_path must have a '.pbm' extension.")
    if output_path.resolve() in {
        left.blockmodel_path.resolve(), right.blockmodel_path.resolve()
    }:
        raise ValueError("output_path must differ from both input paths.")
    if output_path.exists():
        raise FileExistsError(f"Target file already exists: {output_path}")
    duplicates = sorted(set(left.persisted_attributes) & set(right.persisted_attributes))
    if duplicates:
        raise ValueError(f"Duplicate attribute column names: {duplicates}. Rename before merging.")
    if left.crs_key != right.crs_key or left.geometry.world.srs != right.geometry.world.srs:
        raise ValueError("Cannot merge block models with different CRS.")

    lg, rg = left.geometry, right.geometry
    tolerance = 1e-6
    size = np.asarray(lg.local.block_size)
    if not np.allclose(size, rg.local.block_size, atol=tolerance, rtol=0):
        raise ValueError("Block size mismatch between input grids.")
    if not np.allclose(
        lg.world.rotation_matrix, rg.world.rotation_matrix, atol=tolerance, rtol=0
    ):
        raise ValueError("Axis orientation mismatch between input grids.")
    # Local corners alone are not comparable when world origins differ.
    right_corner = lg.world.world_to_local(
        rg.world.local_to_world(np.asarray(rg.local.corner).reshape(3, 1))
    ).ravel()
    grid_offset = (right_corner - np.asarray(lg.local.corner)) / size
    if not np.allclose(grid_offset, np.rint(grid_offset), atol=tolerance, rtol=0):
        raise ValueError("Grid corner misalignment: inputs do not share the same world lattice.")
    encoding = get_world_id_encoding_params(lg.world_id_encoding)
    if encoding != get_world_id_encoding_params(rg.world_id_encoding):
        raise ValueError("Cannot merge models with incompatible world_id encodings.")
    offset, scale, bits = encoding

    def read_frame(model: "ParquetBlockModel") -> pd.DataFrame:
        model._assert_canonical_block_id_invariant()
        table = pq.read_table(model.blockmodel_path)
        # Preserve integer widths and booleans when the join adds nulls.
        frame = table.to_pandas(
            ignore_metadata=True,
            types_mapper=lambda dtype: (
                pd.api.types.pandas_dtype(f"Int{dtype.bit_width}")
                if pa.types.is_signed_integer(dtype)
                else pd.api.types.pandas_dtype(f"UInt{dtype.bit_width}")
                if pa.types.is_unsigned_integer(dtype)
                else pd.BooleanDtype() if pa.types.is_boolean(dtype)
                else None
            ),
        )
        x, y, z = model.geometry.xyz_from_row_index(
            frame["block_id"].to_numpy(dtype=np.int64)
        )
        world_ids = encode_world_coordinates(
            *(axis.astype(np.float32) for axis in (x, y, z)),
            offset=offset, scale=scale, bits_per_axis=bits,
        )
        if "world_id" in frame and (
            frame["world_id"].isna().any()
            or not np.array_equal(frame["world_id"].to_numpy(dtype=np.int64), world_ids)
        ):
            raise ValueError("Input world_id values are inconsistent with its geometry and encoding.")
        if pd.Index(world_ids).has_duplicates:
            raise ValueError("Duplicate world_id keys: encoding cannot uniquely identify input cells.")
        result = frame[model.persisted_attributes].copy()
        result["world_id"] = world_ids
        result["x"], result["y"], result["z"] = x, y, z
        return result

    ldf, rdf = read_frame(left), read_frame(right)
    shared = ldf[["world_id", "x", "y", "z"]].merge(
        rdf[["world_id", "x", "y", "z"]],
        on="world_id", validate="one_to_one", suffixes=("_left", "_right"),
    )
    if not np.allclose(
        shared[["x_left", "y_left", "z_left"]].to_numpy(),
        shared[["x_right", "y_right", "z_right"]].to_numpy(),
        atol=tolerance, rtol=0,
    ):
        raise ValueError("world_id collision: the same key identifies different centroids.")
    merged = ldf.merge(
        rdf[["world_id"] + right.persisted_attributes],
        on="world_id", how=how, validate="one_to_one",
    )
    if how == "outer":
        right_positions = rdf.set_index("world_id")[["x", "y", "z"]]
        for axis in ("x", "y", "z"):
            merged[axis] = merged[axis].fillna(merged["world_id"].map(right_positions[axis]))
    merged = merged.drop(columns="world_id")
    for name in left.persisted_attributes + right.persisted_attributes:
        if isinstance(merged[name].dtype, pd.BooleanDtype) and not merged[name].isna().any():
            merged[name] = merged[name].astype(bool)

    out_geometry = copy.deepcopy(lg)
    if how == "outer":
        if merged.empty:
            raise ValueError("Cannot infer outer geometry from two empty models.")
        local = lg.world.world_to_local(merged[["x", "y", "z"]].to_numpy().T)
        indices = np.rint(
            (local - np.asarray(lg.local.corner)[:, None]) / size[:, None] - 0.5
        ).astype(np.int64)
        lower, upper = indices.min(axis=1), indices.max(axis=1)
        out_geometry.local = LocalGeometry(
            corner=tuple(np.asarray(lg.local.corner) + lower * size),
            block_size=lg.local.block_size,
            shape=tuple(int(v) for v in upper - lower + 1),
        )
    if math.prod(out_geometry.local.shape) > np.iinfo(np.int32).max + 1:
        raise ValueError("Merged geometry exceeds the supported int32 block_id range.")

    # Supply only centroids and attributes: IngestWriter must regenerate every ID.
    block_ids = out_geometry.row_index_from_xyz(
        *(merged[axis].to_numpy() for axis in ("x", "y", "z"))
    )
    merged["x"], merged["y"], merged["z"] = out_geometry.xyz_from_row_index(block_ids)
    merged = merged.iloc[np.argsort(block_ids, kind="stable")].reset_index(drop=True)
    loaded_schema = cls._load_schema(schema) if schema is not None else None
    if schema is None and (left.schema is not None or right.schema is not None):
        base = left.schema if left.schema is not None else right.schema
        loaded_schema = copy.deepcopy(base)
        loaded_schema.columns = {}
        nullable_attributes = set(right.persisted_attributes)
        if how == "outer":
            nullable_attributes.update(left.persisted_attributes)
        # A partial input schema must not filter attributes from the other input.
        loaded_schema.strict = False
        for source in (left.schema, right.schema):
            if source is None:
                continue
            for name, spec in source.columns.items():
                if name in loaded_schema.columns:
                    continue
                column = copy.deepcopy(spec)
                if name in nullable_attributes:
                    column.nullable = True
                    if merged[name].isna().any():
                        dtype = getattr(column.dtype, "type", None)
                        if isinstance(dtype, np.dtype) and dtype.kind in "iu":
                            prefix = "UInt" if dtype.kind == "u" else "Int"
                            column.dtype = pd.api.types.pandas_dtype(f"{prefix}{dtype.itemsize * 8}")
                        elif isinstance(merged[name].dtype, pd.BooleanDtype) and str(column.dtype) == "bool":
                            column.dtype = pd.BooleanDtype()
                loaded_schema.columns[name] = column

    with tempfile.TemporaryDirectory(prefix=".pbm-merge-", dir=output_path.parent) as directory:
        temporary_path = Path(directory) / "merged.pbm"
        IngestWriter(
            input_path=None,
            output_path=temporary_path,
            geometry=out_geometry,
            schema=loaded_schema,
            compression=compression,
        ).write_dataframe(merged)
        candidate = cls(temporary_path, geometry=out_geometry, schema=loaded_schema, validate=True)
        if not candidate.validate_special_columns(sample_size=0):
            raise ValueError("Merged positional columns are inconsistent with the output geometry.")
        if not pq.read_table(temporary_path, columns=["world_id"]).to_pandas()["world_id"].is_unique:
            raise ValueError("Duplicate world_id keys in the output encoding.")
        candidate.close()
        if output_path.exists():
            raise FileExistsError(f"Target file already exists: {output_path}")
        temporary_path.replace(output_path)
    return cls(output_path)
