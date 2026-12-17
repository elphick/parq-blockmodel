"""Tests for pandera schema support in ParquetBlockModel."""
from pathlib import Path
import json

import os
import pandas as pd
import numpy as np
import pytest
import pyarrow as pa
import pyarrow.parquet as pq

os.environ.setdefault("DISABLE_PANDERA_IMPORT_WARNING", "True")
pandera = pytest.importorskip("pandera", reason="pandera not installed")
from pandera.pandas import DataFrameSchema, Column

from parq_blockmodel import ParquetBlockModel, RegularGeometry, LocalGeometry, WorldFrame
from parq_blockmodel.utils.demo_block_model import create_demo_blockmodel


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_demo_parquet(tmp_path: Path) -> Path:
    """Write a small demo block model to a .parquet file and return its path."""
    df = create_demo_blockmodel(
        shape=(3, 3, 3),
        block_size=(1.0, 1.0, 1.0),
        corner=(0.0, 0.0, 0.0),
    )
    parquet_path = tmp_path / "demo.parquet"
    df.drop(columns="block_id").to_parquet(parquet_path, index=False)
    return parquet_path


def _simple_schema(attr_col: str = "depth") -> DataFrameSchema:
    """Return a minimal pandera schema that coerces *attr_col* to float."""
    return DataFrameSchema(
        columns={attr_col: Column(float, coerce=True, nullable=True)},
        strict=False,
    )


# ---------------------------------------------------------------------------
# _load_schema
# ---------------------------------------------------------------------------

def test_load_schema_from_dataframeschema_object():
    schema = _simple_schema()
    loaded = ParquetBlockModel._load_schema(schema)
    assert loaded is schema


def test_load_schema_from_yaml_file(tmp_path):
    pytest.importorskip("df_eval", reason="df-eval not installed")
    from df_eval.pandera import dump_pandera_schema_yaml

    schema = _simple_schema()
    yaml_path = tmp_path / "schema.yaml"
    yaml_path.write_text(dump_pandera_schema_yaml(schema), encoding="utf-8")

    loaded = ParquetBlockModel._load_schema(yaml_path)
    assert isinstance(loaded, DataFrameSchema)


def test_load_schema_invalid_type_raises():
    with pytest.raises(TypeError, match="pandera DataFrameSchema"):
        ParquetBlockModel._load_schema(42)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# __init__ stores schema
# ---------------------------------------------------------------------------

def test_init_stores_schema(tmp_path):
    parquet_path = _make_demo_parquet(tmp_path)
    pbm = ParquetBlockModel.from_parquet(parquet_path)

    schema = _simple_schema()
    pbm2 = ParquetBlockModel(blockmodel_path=pbm.blockmodel_path,
                             geometry=pbm.geometry,
                             schema=schema)
    assert pbm2.schema is schema


def test_init_without_schema_is_none(tmp_path):
    parquet_path = _make_demo_parquet(tmp_path)
    pbm = ParquetBlockModel.from_parquet(parquet_path)
    assert pbm.schema is None


# ---------------------------------------------------------------------------
# from_parquet with schema
# ---------------------------------------------------------------------------

def test_from_parquet_with_schema_stores_schema(tmp_path):
    parquet_path = _make_demo_parquet(tmp_path)
    schema = _simple_schema()
    pbm = ParquetBlockModel.from_parquet(parquet_path, schema=schema)
    assert pbm.schema is schema


def test_from_parquet_without_schema_stores_none(tmp_path):
    parquet_path = _make_demo_parquet(tmp_path)
    pbm = ParquetBlockModel.from_parquet(parquet_path)
    assert pbm.schema is None


def test_from_parquet_schema_coerces_int_to_float(tmp_path):
    """Schema with coerce=True should resolve int→float conflicts across chunks."""
    parquet_path = _make_demo_parquet(tmp_path)

    # Overwrite with a version where 'depth' is integer in one row group
    df = pd.read_parquet(parquet_path)
    df["depth"] = df["depth"].astype(int)
    df.to_parquet(parquet_path)

    schema = DataFrameSchema(
        columns={"depth": Column(float, coerce=True, nullable=True)},
        strict=False,
    )
    pbm = ParquetBlockModel.from_parquet(parquet_path, schema=schema)
    assert pbm.schema is schema


# ---------------------------------------------------------------------------
# from_dataframe with schema
# ---------------------------------------------------------------------------

def test_from_dataframe_with_schema_stores_schema(tmp_path):
    df = create_demo_blockmodel(
        shape=(3, 3, 3), block_size=(1.0, 1.0, 1.0), corner=(0.0, 0.0, 0.0)
    )
    # from_dataframe requires a MultiIndex with names ['x', 'y', 'z']
    df = df.set_index(["x", "y", "z"])
    schema = _simple_schema()
    filename = tmp_path / "demo.parquet"
    pbm = ParquetBlockModel.from_dataframe(df, filename=filename, schema=schema)
    assert pbm.schema is schema


def test_from_dataframe_without_schema_stores_none(tmp_path):
    df = create_demo_blockmodel(
        shape=(3, 3, 3), block_size=(1.0, 1.0, 1.0), corner=(0.0, 0.0, 0.0)
    )
    df = df.set_index(["x", "y", "z"])
    filename = tmp_path / "demo.parquet"
    pbm = ParquetBlockModel.from_dataframe(df, filename=filename)
    assert pbm.schema is None


# ---------------------------------------------------------------------------
# from_geometry with schema
# ---------------------------------------------------------------------------

def test_from_geometry_with_schema_stores_schema(tmp_path):
    geometry = RegularGeometry(
        local=LocalGeometry(
            corner=(0.0, 0.0, 0.0),
            block_size=(1.0, 1.0, 1.0),
            shape=(3, 3, 3),
        ),
        world=WorldFrame(),
    )
    schema = _simple_schema()
    pbm = ParquetBlockModel.from_geometry(
        geometry, path=tmp_path / "geo.pbm", schema=schema
    )
    assert pbm.schema is schema


# ---------------------------------------------------------------------------
# _validate_chunk
# ---------------------------------------------------------------------------

def test_validate_chunk_passes_for_valid_data():
    df = pd.DataFrame({"grade": [1.0, 2.0, 3.0]})
    schema = DataFrameSchema(
        columns={"grade": Column(float, nullable=False)},
        strict=False,
    )
    result = ParquetBlockModel._validate_chunk(df, schema)
    assert list(result["grade"]) == [1.0, 2.0, 3.0]


def test_validate_chunk_coerces_int_to_float():
    df = pd.DataFrame({"grade": [1, 2, 3]})
    schema = DataFrameSchema(
        columns={"grade": Column(float, coerce=True)},
        strict=False,
    )
    result = ParquetBlockModel._validate_chunk(df, schema)
    assert result["grade"].dtype == float


def test_validate_chunk_raises_on_invalid_data():
    df = pd.DataFrame({"grade": ["a", "b", "c"]})
    schema = DataFrameSchema(
        columns={"grade": Column(float, coerce=False)},
        strict=False,
    )
    with pytest.raises(pandera.errors.SchemaErrors):
        ParquetBlockModel._validate_chunk(df, schema)


# ---------------------------------------------------------------------------
# validate() method
# ---------------------------------------------------------------------------

def test_validate_returns_true_with_valid_schema(tmp_path):
    parquet_path = _make_demo_parquet(tmp_path)
    pbm = ParquetBlockModel.from_parquet(parquet_path)
    schema = DataFrameSchema(
        columns={"depth": Column(float, nullable=True)},
        strict=False,
    )
    assert pbm.validate(schema=schema) is True


def test_validate_accepts_yaml_schema_path(tmp_path):
    pytest.importorskip("df_eval", reason="df-eval not installed")
    from df_eval.pandera import dump_pandera_schema_yaml

    parquet_path = _make_demo_parquet(tmp_path)
    schema = _simple_schema()
    yaml_path = tmp_path / "schema.yaml"
    yaml_path.write_text(dump_pandera_schema_yaml(schema), encoding="utf-8")

    pbm = ParquetBlockModel.from_parquet(parquet_path)
    assert pbm.validate(schema=yaml_path) is True

def test_validate_uses_stored_schema_when_none_passed(tmp_path):
    parquet_path = _make_demo_parquet(tmp_path)
    schema = DataFrameSchema(
        columns={"depth": Column(float, nullable=True)},
        strict=False,
    )
    pbm = ParquetBlockModel.from_parquet(parquet_path, schema=schema)
    assert pbm.validate() is True


def test_validate_raises_when_no_schema_available(tmp_path):
    parquet_path = _make_demo_parquet(tmp_path)
    pbm = ParquetBlockModel.from_parquet(parquet_path)
    with pytest.raises(ValueError, match="No schema provided"):
        pbm.validate()


def test_validate_sample_chunks(tmp_path):
    """Passing sample_chunks=1 should only validate the first chunk."""
    parquet_path = _make_demo_parquet(tmp_path)
    schema = DataFrameSchema(
        columns={"depth": Column(float, nullable=True)},
        strict=False,
    )
    pbm = ParquetBlockModel.from_parquet(parquet_path, schema=schema)
    assert pbm.validate(sample_chunks=1) is True


# ---------------------------------------------------------------------------
# Cross-chunk schema conflict (no pandera schema) — cast fallback
# ---------------------------------------------------------------------------

def test_cross_chunk_type_mismatch_resolved_without_schema(tmp_path):
    """Without a schema the cast fallback in _write_canonical_pbm should handle
    cross-chunk int/float differences on attribute columns."""
    shape = (2, 2, 2)
    block_size = (1.0, 1.0, 1.0)
    corner = (0.0, 0.0, 0.0)

    df = create_demo_blockmodel(shape=shape, block_size=block_size, corner=corner).drop(columns="block_id")

    # Force the 'depth' column to int
    df["depth"] = df["depth"].astype(int)
    parquet_path = tmp_path / "mixed.parquet"
    df.to_parquet(parquet_path, index=False, row_group_size=4)

    # Manually write a parquet with two row groups having different dtypes
    # (int64 first half, float64 second half) to simulate the real-world issue.
    half = len(df) // 2
    table1 = pa.Table.from_pandas(df.iloc[:half].assign(depth=df.iloc[:half]["depth"].astype("int64")),
                                   preserve_index=False)
    table2 = pa.Table.from_pandas(df.iloc[half:].assign(depth=df.iloc[half:]["depth"].astype("float64")),
                                   preserve_index=False)
    # Align schemas so the file itself is valid Arrow multi-chunk
    table2 = table2.cast(table1.schema)
    with pq.ParquetWriter(parquet_path, table1.schema) as writer:
        writer.write_table(table1)
        writer.write_table(table2)

    pbm = ParquetBlockModel.from_parquet(parquet_path)
    assert pbm is not None
    assert pbm.data.shape[0] == len(df)


def test_schema_roundtrip_is_recovered_from_pbm_metadata(tmp_path):
    parquet_path = _make_demo_parquet(tmp_path)
    schema = _simple_schema()
    pbm = ParquetBlockModel.from_parquet(parquet_path, schema=schema)

    metadata = pq.read_metadata(pbm.blockmodel_path).metadata or {}
    payload = json.loads(metadata[b"parq-blockmodel"].decode("utf-8"))
    assert "schema_yaml" in payload

    reloaded = ParquetBlockModel(blockmodel_path=pbm.blockmodel_path, geometry=pbm.geometry)
    assert reloaded.schema is not None
    assert set(reloaded.schema.columns) == set(schema.columns)


def test_schema_roundtrip_preserves_compression_policy_metadata(tmp_path):
    parquet_path = _make_demo_parquet(tmp_path)
    schema = DataFrameSchema(
        columns={"depth": Column(float, coerce=True, nullable=True)},
        strict=False,
        metadata={
            "parq-blockmodel": {
                "compression": {
                    "default": {"codec": "snappy", "level": None},
                    "archive": {"codec": "zstd", "level": 9},
                    "columns": {
                        "depth": {"codec": "zstd", "level": 3},
                    },
                }
            }
        },
    )

    pbm = ParquetBlockModel.from_parquet(parquet_path, schema=schema)
    reloaded = ParquetBlockModel(blockmodel_path=pbm.blockmodel_path, geometry=pbm.geometry)

    assert reloaded.schema is not None
    assert reloaded.schema.metadata["parq-blockmodel"]["compression"]["archive"]["level"] == 9


def test_compress_rewrites_metadata_and_uses_archive_policy(tmp_path, monkeypatch):
    parquet_path = _make_demo_parquet(tmp_path)
    pbm = ParquetBlockModel.from_parquet(parquet_path)

    captured = {}
    real_writer = pq.ParquetWriter

    class SpyWriter:
        def __init__(self, path, schema, **kwargs):
            captured["kwargs"] = kwargs
            self._writer = real_writer(path, schema, **kwargs)

        def write_batch(self, batch):
            return self._writer.write_batch(batch)

        def close(self):
            return self._writer.close()

    monkeypatch.setattr(pq, "ParquetWriter", SpyWriter)

    pbm.compress(level=8)

    assert pbm.compression["mode"] == "archive"
    assert pbm.compression["default"] == {"codec": "zstd", "level": 8}
    assert captured["kwargs"]["compression"] == "zstd"
    assert captured["kwargs"]["compression_level"] == 8

    metadata = pq.read_metadata(pbm.blockmodel_path).metadata or {}
    payload = json.loads(metadata[b"parq-blockmodel"].decode("utf-8"))
    assert payload["compression"]["default"]["level"] == 8


def test_compress_uses_schema_column_overrides(tmp_path, monkeypatch):
    parquet_path = _make_demo_parquet(tmp_path)
    schema = DataFrameSchema(
        columns={"depth": Column(float, coerce=True, nullable=True)},
        strict=False,
        metadata={
            "parq-blockmodel": {
                "compression": {
                    "archive": {"codec": "zstd", "level": 7},
                    "columns": {
                        "depth": {"codec": "zstd", "level": 3},
                    },
                }
            }
        },
    )
    pbm = ParquetBlockModel.from_parquet(parquet_path, schema=schema)

    captured = {}
    real_writer = pq.ParquetWriter

    class SpyWriter:
        def __init__(self, path, schema, **kwargs):
            captured["kwargs"] = kwargs
            self._writer = real_writer(path, schema, **kwargs)

        def write_batch(self, batch):
            return self._writer.write_batch(batch)

        def close(self):
            return self._writer.close()

    monkeypatch.setattr(pq, "ParquetWriter", SpyWriter)

    pbm.compress()

    assert captured["kwargs"]["compression"]["depth"] == "zstd"
    assert captured["kwargs"]["compression_level"]["depth"] == 3


def _calculated_schema() -> DataFrameSchema:
    return DataFrameSchema(
        columns={
            "density": Column(float, coerce=True, nullable=True),
            "grade": Column(float, coerce=True, nullable=True, required=False),
            "tonnes": Column(
                float,
                coerce=True,
                nullable=True,
                required=False,
                metadata={"df-eval": {"expr": "density * volume"}},
            ),
            "contained_metal": Column(
                float,
                coerce=True,
                nullable=True,
                required=False,
                metadata={"df-eval": {"expr": "tonnes * grade"}},
            ),
        },
        strict=False,
    )


def test_read_computes_simple_calculated_column(tmp_path):
    pytest.importorskip("df_eval", reason="df-eval not installed")
    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = 2.5
    schema = _calculated_schema()

    pbm = ParquetBlockModel.from_dataframe(
        df[["density"]],
        filename=tmp_path / "simple_calc.parquet",
        schema=schema,
    )
    result = pbm.read(columns=["tonnes"], index="ijk", dense=True)
    assert list(result.columns) == ["tonnes"]
    np.testing.assert_allclose(result["tonnes"].to_numpy(), np.full(len(result), 2.5))


def test_read_computes_chained_calculated_columns(tmp_path):
    pytest.importorskip("df_eval", reason="df-eval not installed")
    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = np.linspace(2.0, 3.4, len(df))
    df["grade"] = np.linspace(0.1, 0.8, len(df))
    schema = _calculated_schema()

    pbm = ParquetBlockModel.from_dataframe(
        df[["density", "grade"]],
        filename=tmp_path / "chained_calc.parquet",
        schema=schema,
    )
    result = pbm.read(columns=["contained_metal"], index="ijk", dense=True)
    expected = df["density"].to_numpy() * df["grade"].to_numpy()
    np.testing.assert_allclose(result["contained_metal"].to_numpy(), expected)


def test_read_include_calculated_materializes_schema_columns(tmp_path):
    pytest.importorskip("df_eval", reason="df-eval not installed")
    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = 2.5
    df["grade"] = 0.5
    schema = _calculated_schema()

    pbm = ParquetBlockModel.from_dataframe(
        df[["density", "grade"]],
        filename=tmp_path / "materialized_calc.parquet",
        schema=schema,
    )
    raw = pbm.read(index="ijk", dense=True)
    assert "tonnes" not in raw.columns
    assert "contained_metal" not in raw.columns

    result = pbm.read(index="ijk", dense=True, include_calculated=True)
    assert "volume" in result.columns
    assert "tonnes" in result.columns
    assert "contained_metal" in result.columns
    np.testing.assert_allclose(result["volume"].to_numpy(), np.full(len(result), 1.0))
    np.testing.assert_allclose(result["tonnes"].to_numpy(), np.full(len(result), 2.5))
    np.testing.assert_allclose(result["contained_metal"].to_numpy(), np.full(len(result), 1.25))


def test_read_calculated_column_raises_without_schema(tmp_path):
    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = 2.5
    pbm = ParquetBlockModel.from_dataframe(
        df[["density"]],
        filename=tmp_path / "no_schema.parquet",
    )
    with pytest.raises(ValueError, match="defined by available df-eval operations|calculated"):
        pbm.read(columns=["tonnes"], index="ijk", dense=True)


def test_read_undefined_requested_column_raises(tmp_path):
    pytest.importorskip("df_eval", reason="df-eval not installed")
    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = 2.5
    schema = _calculated_schema()

    pbm = ParquetBlockModel.from_dataframe(
        df[["density"]],
        filename=tmp_path / "undefined_calc.parquet",
        schema=schema,
    )
    with pytest.raises(ValueError, match="neither on-disk nor defined"):
        pbm.read(columns=["undefined_output"], index="ijk", dense=True)


def test_column_properties_distinguish_persisted_and_calculated(tmp_path):
    pytest.importorskip("df_eval", reason="df-eval not installed")
    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = 2.5
    df["grade"] = 0.5
    schema = _calculated_schema()

    pbm = ParquetBlockModel.from_dataframe(
        df[["density", "grade"]],
        filename=tmp_path / "column_properties.parquet",
        schema=schema,
    )

    assert pbm.persisted_columns == pbm.columns
    assert set(pbm.position_columns) == {"block_id", "world_id", "x", "y", "z", "i", "j", "k"}
    assert set(pbm.persisted_attributes) == {"density", "grade"}
    assert set(pbm.calculated_columns) == {"volume", "tonnes", "contained_metal"}
    assert set(pbm.calculated_attributes) == {"tonnes", "contained_metal"}


def test_read_intrinsic_volume_without_schema(tmp_path):
    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    pbm = ParquetBlockModel.from_dataframe(
        df[["depth"]],
        filename=tmp_path / "intrinsic_volume_only.parquet",
    )
    volume = pbm.read(columns=["volume"], index="ijk", dense=True)["volume"].to_numpy()
    np.testing.assert_allclose(volume, np.full(volume.shape, 1.0))


def test_include_calculated_adds_intrinsic_volume_without_schema(tmp_path):
    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    pbm = ParquetBlockModel.from_dataframe(
        df[["depth"]],
        filename=tmp_path / "intrinsic_volume_include_calculated.parquet",
    )
    out = pbm.read(index="ijk", dense=True, include_calculated=True)
    assert "volume" in out.columns
    np.testing.assert_allclose(out["volume"].to_numpy(), np.full(len(out), 1.0))


def test_column_properties_calculated_columns_empty_without_schema(tmp_path):
    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = 2.5
    pbm = ParquetBlockModel.from_dataframe(
        df[["density"]],
        filename=tmp_path / "column_properties_no_schema.parquet",
    )
    assert pbm.calculated_columns == ["volume"]
    assert pbm.calculated_attributes == []


# ---------------------------------------------------------------------------
# Engine Registration (Options 1 & 2)
# ---------------------------------------------------------------------------

def test_engine_initializer_at_construction(tmp_path):
    """engine_initializer provided at construction time works."""
    pytest.importorskip("df_eval", reason="df-eval not installed")
    from df_eval import DictResolver
    
    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = 2.5
    
    # Create a DictResolver for density classification
    density_class_resolver = DictResolver({
        2.0: "Low",
        2.5: "Medium",
        3.0: "High",
    }, default="Unknown")
    
    def setup_engine(engine):
        engine.register_resolver("density_class", density_class_resolver)
        return engine
    
    # Create schema with lookup operation that uses resolver
    schema = DataFrameSchema(
        columns={
            "density": Column(float, coerce=True, nullable=True),
            "density_name": Column(
                str,
                coerce=True,
                nullable=True,
                required=False,
                metadata={"df-eval": {
                    "lookup": {
                        "resolver": "density_class",
                        "key": "density",
                        "on_missing": "default"
                    }
                }},
            ),
        },
        strict=False,
    )
    
    pbm = ParquetBlockModel.from_dataframe(
        df[["density"]],
        filename=tmp_path / "with_initializer.parquet",
        schema=schema,
        engine_initializer=setup_engine,
    )
    
    # Verify schema was stored
    assert pbm.schema is not None
    assert pbm._engine_initializer is setup_engine


def test_configure_engine_post_load(tmp_path):
    """configure_engine() method stores initializer for post-load configuration."""
    pytest.importorskip("df_eval", reason="df-eval not installed")
    from df_eval import DictResolver
    
    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = 2.5
    
    rock_type_resolver = DictResolver({
        1: "Granite",
        2: "Diorite",
        3: "Gabbro",
    })
    
    def setup_engine(engine):
        engine.register_resolver("rock_type", rock_type_resolver)
        return engine
    
    schema = DataFrameSchema(
        columns={
            "density": Column(float, coerce=True, nullable=True),
        },
        strict=False,
    )
    
    pbm = ParquetBlockModel.from_dataframe(
        df[["density"]],
        filename=tmp_path / "post_config.parquet",
        schema=schema,
    )
    
    assert pbm._engine_initializer is None
    
    pbm.configure_engine(setup_engine)
    assert pbm._engine_initializer is setup_engine


def test_engine_initializer_none_by_default(tmp_path):
    """engine_initializer defaults to None for backward compatibility."""
    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = 2.5
    
    pbm = ParquetBlockModel.from_dataframe(
       df[["density"]],
       filename=tmp_path / "no_initializer.parquet",
    )
    
    assert pbm._engine_initializer is None


def test_configure_engine_can_be_called_multiple_times(tmp_path):
    """configure_engine() can be called multiple times."""
    pytest.importorskip("df_eval", reason="df-eval not installed")
    
    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = 2.5
    
    def setup1(engine):
       return engine
    
    def setup2(engine):
       return engine
    
    schema = DataFrameSchema(
       columns={"density": Column(float, nullable=True)},
       strict=False,
    )
    
    pbm = ParquetBlockModel.from_dataframe(
       df[["density"]],
       filename=tmp_path / "reconfig.parquet",
       schema=schema,
    )
    
    pbm.configure_engine(setup1)
    assert pbm._engine_initializer is setup1
    
    pbm.configure_engine(setup2)
    assert pbm._engine_initializer is setup2


def test_read_without_engine_initializer_works(tmp_path):
    """Reading without engine_initializer still works (backward compat)."""
    pytest.importorskip("df_eval", reason="df-eval not installed")
    
    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = 2.5
    
    schema = _calculated_schema()
    
    pbm = ParquetBlockModel.from_dataframe(
       df[["density"]],
       filename=tmp_path / "simple_read.parquet",
       schema=schema,
    )
    
    # Should work without engine_initializer
    result = pbm.read(columns=["tonnes"], index="ijk", dense=True)
    assert "tonnes" in result.columns
    np.testing.assert_allclose(result["tonnes"].to_numpy(), np.full(len(result), 2.5))


def test_pipeline_function_is_lazy_after_cold_open(tmp_path, caplog):
    pytest.importorskip("df_eval", reason="df-eval not installed")
    from df_eval import Engine

    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = np.arange(len(df), dtype=float) + 1
    schema = DataFrameSchema(
        columns={
            "density": Column(float, required=True),
            "pipeline_result": Column(
                float,
                required=False,
                metadata={
                    "df-eval": {
                        "function": {
                            "name": "double_density",
                            "inputs": ["density"],
                            "outputs": ["pipeline_result"],
                        }
                    }
                },
            ),
        },
        strict=False,
    )

    def setup_engine(engine: Engine):
        engine.register_pipeline_function(
            "double_density", lambda data: data["density"] * 2
        )
        return engine

    created = ParquetBlockModel.from_dataframe(
        df[["density"]],
        filename=tmp_path / "pipeline_calc.parquet",
        schema=schema,
        engine_initializer=setup_engine,
    )
    assert "pipeline_result" not in created.persisted_columns
    assert "pipeline_result" in created.calculated_attributes

    metadata = pq.read_metadata(created.blockmodel_path).metadata
    assert metadata[b"parq-blockmodel.pipeline_functions"] == b'["double_density"]'

    cold_open = ParquetBlockModel(
        created.blockmodel_path,
        engine_initializer=setup_engine,
    )
    assert "pipeline_result" in cold_open.calculated_attributes
    result = cold_open.read(columns=["pipeline_result"], index="ijk")
    persisted = cold_open.read(columns=["density"], index="ijk")
    np.testing.assert_allclose(result["pipeline_result"], persisted["density"] * 2)

    with caplog.at_level("WARNING"):
        unavailable = ParquetBlockModel(created.blockmodel_path)
    assert "no engine_initializer was supplied" in caplog.text
    assert "pipeline_result" not in unavailable.calculated_attributes


def test_pipeline_function_without_matching_registration_warns_and_skips(tmp_path, caplog):
    pytest.importorskip("df_eval", reason="df-eval not installed")
    from df_eval import Engine

    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = 2.5
    schema = DataFrameSchema(
        columns={
            "density": Column(float, required=True),
            "pipeline_result": Column(
                float,
                required=False,
                metadata={
                    "df-eval": {
                        "function": {
                            "name": "double_density",
                            "inputs": ["density"],
                            "outputs": ["pipeline_result"],
                        }
                    }
                },
            ),
        },
        strict=False,
    )

    def setup_engine(engine: Engine):
        engine.register_pipeline_function(
            "double_density", lambda data: data["density"] * 2
        )
        return engine

    created = ParquetBlockModel.from_dataframe(
        df[["density"]],
        filename=tmp_path / "pipeline_missing_registration.parquet",
        schema=schema,
        engine_initializer=setup_engine,
    )

    def setup_other_engine(engine: Engine):
        engine.register_pipeline_function("another_function", lambda data: data)
        return engine

    with caplog.at_level("WARNING"):
        opened = ParquetBlockModel(
            created.blockmodel_path,
            engine_initializer=setup_other_engine,
        )

    assert "not registered by the supplied engine_initializer" in caplog.text
    assert "pipeline_result" not in opened.calculated_attributes


def test_pipeline_function_from_parquet_is_lazy_after_cold_open(tmp_path):
    pytest.importorskip("df_eval", reason="df-eval not installed")
    from df_eval import Engine

    df = create_demo_blockmodel(shape=(2, 2, 2))
    df["density"] = 3.0
    source_path = tmp_path / "pipeline_source.parquet"
    df.drop(columns="block_id").to_parquet(source_path, index=False)
    schema = DataFrameSchema(
        columns={
            "density": Column(float, required=True),
            "pipeline_result": Column(
                float,
                required=False,
                metadata={
                    "df-eval": {
                        "function": {
                            "name": "double_density",
                            "inputs": ["density"],
                            "outputs": ["pipeline_result"],
                        }
                    }
                },
            ),
        },
        strict=False,
    )

    def setup_engine(engine: Engine):
        engine.register_pipeline_function(
            "double_density", lambda data: data["density"] * 2
        )
        return engine

    created = ParquetBlockModel.from_parquet(
        source_path,
        schema=schema,
        engine_initializer=setup_engine,
    )
    assert "pipeline_result" not in created.persisted_columns

    cold_open = ParquetBlockModel(
        created.blockmodel_path,
        engine_initializer=setup_engine,
    )
    result = cold_open.read(columns=["pipeline_result"], index="ijk")
    np.testing.assert_allclose(result["pipeline_result"], 6.0)


# ---------------------------------------------------------------------------
# Phase 1 & 2: Extract Required Columns & Persist Calculated Columns
# ---------------------------------------------------------------------------

def test_extract_required_columns_from_schema_includes_required_true():
    """_extract_required_columns_from_schema should include columns with required=True."""
    schema = DataFrameSchema(
       columns={
           "persisted_col": Column(float, required=True),
           "calc_col": Column(float, required=False),
       },
       strict=False,
    )
    required = ParquetBlockModel._extract_required_columns_from_schema(schema)
    assert "persisted_col" in required
    assert "calc_col" not in required


def test_extract_required_columns_defaults_to_required_true():
    """_extract_required_columns_from_schema should default to required=True if not specified."""
    schema = DataFrameSchema(
       columns={
           "default_col": Column(float),  # No required= specified, defaults to True
           "explicit_false": Column(float, required=False),
       },
       strict=False,
    )
    required = ParquetBlockModel._extract_required_columns_from_schema(schema)
    assert "default_col" in required
    assert "explicit_false" not in required


def test_extract_required_columns_empty_schema():
    """_extract_required_columns_from_schema should return empty set for None schema."""
    required = ParquetBlockModel._extract_required_columns_from_schema(None)
    assert required == set()


def test_from_dataframe_excludes_non_required_columns_from_persisted(tmp_path):
    """Columns with required=False should NOT be persisted to disk by from_dataframe."""
    pytest.importorskip("df_eval", reason="df-eval not installed")
    
    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = 2.5
    df["grade"] = 0.5
    
    schema = DataFrameSchema(
       columns={
           "density": Column(float, required=True),
           "grade": Column(float, required=True),
           "tonnes": Column(
               float,
               required=False,
               metadata={"df-eval": {"expr": "density * volume"}}
           ),
       },
       strict=False,
    )
    
    pbm = ParquetBlockModel.from_dataframe(
       df[["density", "grade"]],
       filename=tmp_path / "exclude_non_required.parquet",
       schema=schema,
    )
    
    # tonnes should NOT be in persisted columns
    assert "tonnes" not in pbm.persisted_columns
    assert "tonnes" in pbm.calculated_columns
    
    # Reading raw data should NOT include tonnes
    raw = pbm.read(index="ijk", dense=True)
    assert "tonnes" not in raw.columns


def test_from_parquet_excludes_non_required_columns_from_persisted(tmp_path):
    """Columns with required=False should NOT be persisted by from_parquet."""
    pytest.importorskip("df_eval", reason="df-eval not installed")
    
    df = create_demo_blockmodel(shape=(2, 2, 2))
    df["density"] = 2.5
    source_parquet = tmp_path / "source.parquet"
    df.drop(columns="block_id").to_parquet(source_parquet, index=False)
    
    schema = DataFrameSchema(
       columns={
           "density": Column(float, required=True),
           "tonnes": Column(
               float,
               required=False,
               metadata={"df-eval": {"expr": "density * volume"}}
           ),
       },
       strict=False,
    )
    
    pbm = ParquetBlockModel.from_parquet(source_parquet, schema=schema)
    
    # tonnes should NOT be in persisted columns
    assert "tonnes" not in pbm.persisted_columns
    assert "tonnes" in pbm.calculated_columns
    
    # Reading raw data should NOT include tonnes
    raw = pbm.read(index="ijk", dense=True)
    assert "tonnes" not in raw.columns


def test_from_parquet_strict_filter_persists_only_schema_columns(tmp_path):
    """strict='filter' should drop non-schema source attributes during ingest."""
    df = create_demo_blockmodel(shape=(2, 2, 2))
    df["density"] = np.linspace(2.0, 3.0, len(df))
    df["waste"] = np.linspace(10.0, 20.0, len(df))
    source_parquet = tmp_path / "strict_filter_source.parquet"
    df.drop(columns="block_id").to_parquet(source_parquet, index=False)

    schema = DataFrameSchema(
        columns={"density": Column(float, required=True)},
        strict="filter",
    )

    pbm = ParquetBlockModel.from_parquet(source_parquet, schema=schema)

    assert "density" in pbm.persisted_columns
    assert "waste" not in pbm.persisted_columns
    assert {"block_id", "world_id", "i", "j", "k", "x", "y", "z"}.issubset(set(pbm.persisted_columns))

    raw = pbm.read(index="ijk", dense=True)
    assert "density" in raw.columns
    assert "waste" not in raw.columns


def test_from_dataframe_strict_filter_persists_only_schema_columns(tmp_path):
    """strict='filter' should drop non-schema dataframe attributes during ingest."""
    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = np.linspace(2.0, 3.0, len(df))
    df["waste"] = np.linspace(10.0, 20.0, len(df))

    schema = DataFrameSchema(
        columns={"density": Column(float, required=True)},
        strict="filter",
    )

    pbm = ParquetBlockModel.from_dataframe(
        df[["density", "waste"]],
        filename=tmp_path / "strict_filter_dataframe.parquet",
        schema=schema,
    )

    assert "density" in pbm.persisted_columns
    assert "waste" not in pbm.persisted_columns
    assert {"block_id", "world_id", "i", "j", "k", "x", "y", "z"}.issubset(set(pbm.persisted_columns))

    raw = pbm.read(index="ijk", dense=True)
    assert "density" in raw.columns
    assert "waste" not in raw.columns


def test_from_parquet_strict_filter_excludes_non_required_df_eval_columns(tmp_path):
    """strict='filter' should not persist required=False df-eval columns."""
    pytest.importorskip("df_eval", reason="df-eval not installed")

    df = create_demo_blockmodel(shape=(2, 2, 2))
    df["density"] = 2.5
    source_parquet = tmp_path / "strict_filter_df_eval_source.parquet"
    df.drop(columns="block_id").to_parquet(source_parquet, index=False)

    schema = DataFrameSchema(
       columns={
           "density": Column(float, required=True),
           "tonnes": Column(
               float,
               required=False,
               metadata={"df-eval": {"expr": "density * volume"}},
           ),
       },
       strict="filter",
    )

    pbm = ParquetBlockModel.from_parquet(source_parquet, schema=schema)
    assert "tonnes" not in pbm.persisted_columns
    assert "tonnes" in pbm.calculated_columns

    raw = pbm.read(index="ijk", dense=True)
    assert "tonnes" not in raw.columns


def test_from_dataframe_strict_filter_excludes_non_required_df_eval_columns(tmp_path):
    """strict='filter' should not persist required=False df-eval dataframe columns."""
    pytest.importorskip("df_eval", reason="df-eval not installed")

    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = 2.5

    schema = DataFrameSchema(
       columns={
           "density": Column(float, required=True),
           "tonnes": Column(
               float,
               required=False,
               metadata={"df-eval": {"expr": "density * volume"}},
           ),
       },
       strict="filter",
    )

    pbm = ParquetBlockModel.from_dataframe(
       df[["density"]],
       filename=tmp_path / "strict_filter_df_eval_dataframe.parquet",
       schema=schema,
    )
    assert "tonnes" not in pbm.persisted_columns
    assert "tonnes" in pbm.calculated_columns

    raw = pbm.read(index="ijk", dense=True)
    assert "tonnes" not in raw.columns


def test_from_parquet_strict_filter_persists_optional_schema_columns(tmp_path):
    """strict='filter' should persist schema-defined optional columns from source."""
    df = create_demo_blockmodel(shape=(2, 2, 2))
    df["density"] = np.linspace(2.0, 3.0, len(df))
    df["waste"] = np.linspace(10.0, 20.0, len(df))
    source_parquet = tmp_path / "strict_filter_optional_source.parquet"
    df.drop(columns="block_id").to_parquet(source_parquet, index=False)

    schema = DataFrameSchema(
        columns={
            "density": Column(float, required=True),
            "waste": Column(float, required=False),
        },
        strict="filter",
    )

    pbm = ParquetBlockModel.from_parquet(source_parquet, schema=schema)
    assert "density" in pbm.persisted_columns
    assert "waste" in pbm.persisted_columns


def test_from_dataframe_persists_calculated_columns_with_required_true(tmp_path):
    """Calculated columns with required=True should be persisted to disk."""
    pytest.importorskip("df_eval", reason="df-eval not installed")
    
    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = 2.5
    
    schema = DataFrameSchema(
       columns={
           "density": Column(float, required=True),
           "tonnes": Column(
               float,
               required=True,  # This should be persisted
               metadata={"df-eval": {"expr": "density * volume"}}
           ),
       },
       strict=False,
    )
    
    pbm = ParquetBlockModel.from_dataframe(
       df[["density"]],
       filename=tmp_path / "persist_required.parquet",
       schema=schema,
    )
    
    # tonnes should be in persisted columns
    assert "tonnes" in pbm.persisted_columns
    
    # Reading raw data should include tonnes
    raw = pbm.read(index="ijk", dense=True)
    assert "tonnes" in raw.columns
    np.testing.assert_allclose(raw["tonnes"].to_numpy(), np.full(len(raw), 2.5))


def test_from_parquet_persists_calculated_columns_with_required_true(tmp_path):
    """Calculated columns with required=True should be persisted by from_parquet."""
    pytest.importorskip("df_eval", reason="df-eval not installed")
    
    df = create_demo_blockmodel(shape=(2, 2, 2))
    df["density"] = 2.5
    source_parquet = tmp_path / "source.parquet"
    df.drop(columns="block_id").to_parquet(source_parquet, index=False)
    
    schema = DataFrameSchema(
       columns={
           "density": Column(float, required=True),
           "tonnes": Column(
               float,
               required=True,  # This should be persisted
               metadata={"df-eval": {"expr": "density * volume"}}
           ),
       },
       strict=False,
    )
    
    pbm = ParquetBlockModel.from_parquet(source_parquet, schema=schema)
    
    # tonnes should be in persisted columns
    assert "tonnes" in pbm.persisted_columns
    
    # Reading raw data should include tonnes
    raw = pbm.read(index="ijk", dense=True)
    assert "tonnes" in raw.columns
    np.testing.assert_allclose(raw["tonnes"].to_numpy(), np.full(len(raw), 2.5))


def test_from_dataframe_persists_chained_calculated_columns(tmp_path):
    """Chained calculated columns should be persisted correctly."""
    pytest.importorskip("df_eval", reason="df-eval not installed")
    
    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = np.linspace(2.0, 3.0, len(df))
    df["grade"] = np.linspace(0.1, 0.5, len(df))
    
    schema = DataFrameSchema(
       columns={
           "density": Column(float, required=True),
           "grade": Column(float, required=True),
           "tonnes": Column(
               float,
               required=True,
               metadata={"df-eval": {"expr": "density * volume"}}
           ),
           "contained_metal": Column(
               float,
               required=True,
               metadata={"df-eval": {"expr": "tonnes * grade"}}
           ),
       },
       strict=False,
    )
    
    pbm = ParquetBlockModel.from_dataframe(
       df[["density", "grade"]],
       filename=tmp_path / "chained_calc_persist.parquet",
       schema=schema,
    )
    
    # Both calculated columns should be persisted
    assert "tonnes" in pbm.persisted_columns
    assert "contained_metal" in pbm.persisted_columns
    
    # Reading raw data should include both
    raw = pbm.read(index="ijk", dense=True)
    assert "tonnes" in raw.columns
    assert "contained_metal" in raw.columns
    
    # Verify calculations are correct
    expected_tonnes = df["density"].to_numpy() * 1.0  # volume = 1.0
    expected_metal = expected_tonnes * df["grade"].to_numpy()
    np.testing.assert_allclose(raw["tonnes"].to_numpy(), expected_tonnes, rtol=1e-5)
    np.testing.assert_allclose(raw["contained_metal"].to_numpy(), expected_metal, rtol=1e-5)


def test_validation_remains_read_only_after_from_parquet(tmp_path):
    """Validation with external schema should not modify .pbm file."""
    pytest.importorskip("df_eval", reason="df-eval not installed")
    
    df = create_demo_blockmodel(shape=(2, 2, 2))
    df["density"] = 2.5
    source_parquet = tmp_path / "source.parquet"
    df.drop(columns="block_id").to_parquet(source_parquet, index=False)
    
    # Create without schema
    pbm = ParquetBlockModel.from_parquet(source_parquet)
    pbm_size_before = pbm.blockmodel_path.stat().st_size
    
    # Validate with external schema (should not modify file)
    schema = DataFrameSchema(
       columns={"density": Column(float, coerce=True)},
       strict=False,
    )
    assert pbm.validate(schema=schema) is True
    
    pbm_size_after = pbm.blockmodel_path.stat().st_size
    assert pbm_size_before == pbm_size_after  # File size should not change
    
    # Persisted columns should not change
    assert "density" in pbm.persisted_columns
    
    # Re-read and verify data unchanged
    raw = pbm.read(index="ijk", dense=True)
    assert "density" in raw.columns


def test_from_parquet_alias_is_applied_before_dependent_calculations(tmp_path):
    """Alias + decimals metadata should run before dependent calculations."""
    pytest.importorskip("df_eval", reason="df-eval not installed")

    df = create_demo_blockmodel(shape=(2, 2, 2))
    df["deposit"] = np.linspace(0.12345, 0.82345, len(df))
    source_parquet = tmp_path / "alias_source.parquet"
    df.drop(columns="block_id").to_parquet(source_parquet, index=False)

    schema = DataFrameSchema(
        columns={
            "deposit_code": Column(
                float,
                required=True,
                metadata={"df-eval": {"alias": "deposit", "decimals": 3}},
            ),
            "deposit_plus_one": Column(
                float,
                required=True,
                metadata={"df-eval": {"expr": "deposit_code + 1"}},
            ),
        },
        strict=False,
    )

    pbm = ParquetBlockModel.from_parquet(source_parquet, schema=schema)
    out = pbm.read(columns=["deposit_code", "deposit_plus_one"], index="ijk", dense=True)
    expected = np.round(df["deposit"].to_numpy(), 3)
    np.testing.assert_allclose(out["deposit_code"].to_numpy(), expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(out["deposit_plus_one"].to_numpy(), expected + 1.0, rtol=0, atol=1e-12)


def test_from_parquet_alias_only_is_applied_before_validation_and_persisted(tmp_path):
    """Alias-only metadata should run before validation and persist rounded output."""
    pytest.importorskip("df_eval", reason="df-eval not installed")

    df = create_demo_blockmodel(shape=(2, 2, 2))
    df["deposit"] = np.linspace(0.12345, 0.82345, len(df))
    source_parquet = tmp_path / "alias_only_source.parquet"
    df.drop(columns="block_id").to_parquet(source_parquet, index=False)

    schema = DataFrameSchema(
        columns={
            "deposit_code": Column(
                float,
                required=True,
                metadata={"df-eval": {"alias": "deposit", "decimals": 3}},
            ),
        },
        strict=False,
    )

    pbm = ParquetBlockModel.from_parquet(source_parquet, schema=schema)
    out = pbm.read(columns=["deposit_code"], index="ijk", dense=True)
    expected = np.round(df["deposit"].to_numpy(), 3)
    np.testing.assert_allclose(out["deposit_code"].to_numpy(), expected, rtol=0, atol=1e-12)


def test_from_parquet_alias_refreshes_attributes(tmp_path):
    """Alias-only metadata should refresh the instance attribute cache."""
    pytest.importorskip("df_eval", reason="df-eval not installed")

    df = create_demo_blockmodel(shape=(2, 2, 2))
    df["deposit"] = np.linspace(0.12345, 0.82345, len(df))
    source_parquet = tmp_path / "alias_attributes_source.parquet"
    df.drop(columns="block_id").to_parquet(source_parquet, index=False)

    schema = DataFrameSchema(
        columns={
            "deposit_code": Column(
                float,
                required=True,
                metadata={"df-eval": {"alias": "deposit", "decimals": 3}},
            ),
        },
        strict=False,
    )

    pbm = ParquetBlockModel.from_parquet(source_parquet, schema=schema)
    assert "deposit_code" in pbm.attributes
    assert "deposit" not in pbm.attributes


def test_from_parquet_persists_schema_columns_in_schema_order(tmp_path):
    """Schema-defined persisted columns should follow schema definition order."""
    pytest.importorskip("df_eval", reason="df-eval not installed")

    df = create_demo_blockmodel(shape=(2, 2, 2))
    df["density"] = 2.5
    df["grade"] = np.linspace(0.1, 0.8, len(df))
    df["deposit"] = np.linspace(0.12345, 0.82345, len(df))
    source_parquet = tmp_path / "schema_order_source.parquet"
    df.drop(columns="block_id").to_parquet(source_parquet, index=False)

    schema = DataFrameSchema(
        columns={
            "grade": Column(float, required=True),
            "deposit_code": Column(
                float,
                required=True,
                metadata={"df-eval": {"alias": "deposit", "decimals": 3}},
            ),
            "tonnes": Column(
                float,
                required=True,
                metadata={"df-eval": {"expr": "density * volume"}},
            ),
        },
        strict=False,
    )

    pbm = ParquetBlockModel.from_parquet(source_parquet, schema=schema)
    persisted_columns = pq.read_table(pbm.blockmodel_path).column_names

    # Check relative order of schema-defined columns.
    grade_idx = persisted_columns.index("grade")
    deposit_code_idx = persisted_columns.index("deposit_code")
    tonnes_idx = persisted_columns.index("tonnes")
    assert grade_idx < deposit_code_idx < tonnes_idx


def test_materialise_computes_pipeline_output_before_dependent_lookup(tmp_path):
    pytest.importorskip("df_eval", reason="df-eval not installed")
    from df_eval import Engine, DictResolver

    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = np.arange(len(df), dtype=float) + 1
    schema = DataFrameSchema(
        columns={
            "density": Column(float, required=True),
            "category": Column(
                str,
                required=False,
                metadata={
                    "df-eval": {
                        "function": {
                            "name": "categorise",
                            "inputs": ["density"],
                            "outputs": ["category"],
                        }
                    }
                },
            ),
            "category_num": Column(
                int,
                required=False,
                metadata={
                    "df-eval": {
                        "lookup": {
                            "resolver": "category_lookup",
                            "key": "category",
                            "on_missing": "default",
                        }
                    }
                },
            ),
        },
        strict=False,
    )

    def setup_engine(engine: Engine):
        engine.register_pipeline_function(
            "categorise",
            lambda data: pd.Series(
                np.where(data["density"] > 4, "high", "low"),
                index=data.index,
            ),
        )
        engine.register_resolver(
            "category_lookup",
            DictResolver({"low": 1, "high": 2}),
        )
        return engine

    created = ParquetBlockModel.from_dataframe(
        df,
        filename=tmp_path / "pipeline_lookup.parquet",
        schema=schema,
        engine_initializer=setup_engine,
    )
    assert "category" not in created.persisted_columns

    materialized = created.materialise(setup_engine)

    assert "category" in materialized.persisted_columns
    assert "category_num" in materialized.persisted_columns
    result = materialized.read(columns=["category", "category_num"], index=None)
    assert set(result["category"]) == {"low", "high"}
    assert set(result["category_num"]) == {1, 2}


def test_materialise_persists_pipeline_columns_without_engine(tmp_path):
    pytest.importorskip("df_eval", reason="df-eval not installed")
    from df_eval import Engine

    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = np.arange(len(df), dtype=float) + 1
    schema = DataFrameSchema(
        columns={
            "density": Column(float, required=True),
            "pipeline_result": Column(
                float,
                required=False,
                nullable=False,
                checks=pandera.Check.isin([float(value) for value in range(1, 8)]),
                metadata={
                    "df-eval": {
                        "function": {
                            "name": "nullable_density",
                            "inputs": ["density"],
                            "outputs": ["pipeline_result"],
                        }
                    }
                },
            ),
            "not_present": Column(float),
        },
        strict=False,
    )

    def setup_engine(engine: Engine):
        engine.register_pipeline_function(
            "nullable_density",
            lambda data: data["density"].where(data["density"] < 8),
        )
        return engine

    thin_schema = DataFrameSchema(
        columns={
            "density": Column(float, required=True),
            "pipeline_result": schema.columns["pipeline_result"],
        },
        strict=False,
    )
    thin = ParquetBlockModel.from_dataframe(
        df[["density"]],
        filename=tmp_path / "thin_pipeline_model.parquet",
        schema=thin_schema,
        engine_initializer=setup_engine,
    )
    cold_open = ParquetBlockModel(thin.blockmodel_path, schema=schema)
    assert "pipeline_result" not in cold_open.calculated_columns

    materialized = cold_open.materialise(setup_engine)

    assert materialized.blockmodel_path == thin.blockmodel_path
    assert materialized._engine_initializer is None
    assert "pipeline_result" in materialized.persisted_columns
    assert "pipeline_result" not in materialized.calculated_columns
    assert materialized.schema.columns["not_present"].required is False
    assert materialized.schema.columns["pipeline_result"].nullable is True
    assert materialized.schema.columns["pipeline_result"].checks
    result = materialized.read(columns=["pipeline_result"], index=None)
    assert result["pipeline_result"].isna().sum() == 1

    metadata = pq.read_metadata(materialized.blockmodel_path).metadata
    assert b"parq-blockmodel.pipeline_functions" not in metadata
    embedded_schema = ParquetBlockModel._load_embedded_schema(materialized.blockmodel_path)
    assert embedded_schema.columns["pipeline_result"].metadata is None


def test_materialise_writes_to_output_path_without_replacing_source(tmp_path):
    pytest.importorskip("df_eval", reason="df-eval not installed")
    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = 2.5
    schema = DataFrameSchema(
        columns={
            "density": Column(float),
            "tonnes": Column(
                float,
                required=False,
                metadata={"df-eval": {"expr": "density * 2"}},
            ),
        },
        strict=False,
    )
    thin = ParquetBlockModel.from_dataframe(
        df[["density"]],
        filename=tmp_path / "thin_output_path.parquet",
        schema=schema,
    )
    original_columns = list(thin.persisted_columns)
    output_path = tmp_path / "fat_output_path.pbm"

    materialized = thin.materialise(output_path=output_path)

    assert materialized.blockmodel_path == output_path
    assert "tonnes" in materialized.persisted_columns
    assert list(ParquetBlockModel(thin.blockmodel_path).persisted_columns) == original_columns


def test_materialise_rejects_invalid_calculated_values_before_replacing_source(tmp_path):
    pytest.importorskip("df_eval", reason="df-eval not installed")
    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = 2.5
    schema = DataFrameSchema(
        columns={
            "density": Column(float),
            "tonnes": Column(
                float,
                required=False,
                checks=pandera.Check.isin([0.0, 1.0]),
                metadata={"df-eval": {"expr": "density * 2"}},
            ),
        },
        strict=False,
    )
    thin = ParquetBlockModel.from_dataframe(
        df[["density"]],
        filename=tmp_path / "invalid_materialise.parquet",
        schema=schema,
    )
    original_columns = list(thin.persisted_columns)

    with pytest.raises(pandera.errors.SchemaErrors):
        thin.materialise()

    assert list(ParquetBlockModel(thin.blockmodel_path).persisted_columns) == original_columns
