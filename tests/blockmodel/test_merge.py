"""Spatial merge preserves geometry, identities, attributes and input files."""
import copy

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pandera.pandas import Column, DataFrameSchema
from pandera.errors import SchemaErrors

from parq_blockmodel import LocalGeometry, ParquetBlockModel, RegularGeometry, WorldFrame
from parq_blockmodel.crs import CRSDef
from parq_blockmodel.io.ingest_writer import IngestWriter
from parq_blockmodel.utils.geometry_utils import angles_to_axes
from parq_blockmodel.utils.spatial_encoding import (
    encode_world_coordinates,
    get_world_id_encoding_params,
)


def make_model(tmp_path, name, corner=(10, 10, 10), shape=(3, 3, 3),
               size=(1, 1, 1), world=None, schema=None, rows=None, encoding=None):
    geometry = RegularGeometry(
        local=LocalGeometry(corner=corner, block_size=size, shape=shape),
        world=world or WorldFrame(),
        world_id_encoding=encoding,
    )
    ids = np.arange(np.prod(shape)) if rows is None else np.asarray(rows, dtype=np.int64)
    xyz = geometry.xyz_from_row_index(ids)
    frame = pd.DataFrame(
        {name: np.arange(len(ids), dtype=float)},
        index=pd.MultiIndex.from_arrays(xyz, names=["x", "y", "z"]),
    ).sort_index()
    path = tmp_path / f"{name}.pbm"
    IngestWriter(
        input_path=None, output_path=path, geometry=geometry, schema=schema,
    ).write_dataframe(frame.reset_index())
    return ParquetBlockModel(path)


def assert_canonical(model):
    reopened = ParquetBlockModel(model.blockmodel_path, validate=True)
    frame = pq.read_table(reopened.blockmodel_path).to_pandas()
    assert set(model.SPECIAL_COLUMN_ORDER).issubset(frame)
    assert frame[model.SPECIAL_COLUMN_ORDER].notna().all().all()
    assert reopened.validate_special_columns(sample_size=0)
    assert frame["world_id"].is_unique
    assert frame["block_id"].is_monotonic_increasing
    for column, dtype in model.SPECIAL_COLUMN_DTYPES.items():
        assert frame[column].dtype == dtype
    expected = model.geometry.row_index_from_ijk(
        *(frame[c].to_numpy() for c in ("i", "j", "k"))
    )
    np.testing.assert_array_equal(frame["block_id"], expected)
    for column, values in zip(("i", "j", "k"), model.geometry.ijk_from_row_index(expected)):
        np.testing.assert_array_equal(frame[column], values)
    for column, values in zip(("x", "y", "z"), model.geometry.xyz_from_row_index(expected)):
        np.testing.assert_array_equal(frame[column], values.astype(np.float32))
    offset, scale, bits = get_world_id_encoding_params(model.geometry.world_id_encoding)
    np.testing.assert_array_equal(
        frame["world_id"],
        encode_world_coordinates(
            *(frame[c].to_numpy() for c in ("x", "y", "z")),
            offset=offset, scale=scale, bits_per_axis=bits,
        ),
    )
    return frame


@pytest.mark.parametrize("how,count", [("left", 27), ("outer", 64)])
def test_merge_broader_right(tmp_path, how, count):
    left = make_model(tmp_path, "left")
    right = make_model(tmp_path, "right", shape=(4, 4, 4))
    before = [m.blockmodel_path.read_bytes() for m in (left, right)]
    out = ParquetBlockModel.merge(left, right, tmp_path / "out.pbm", how=how)
    frame = assert_canonical(out)
    assert len(frame) == count
    assert set(out.attributes) == {"left", "right"}
    assert frame["left"].isna().sum() == count - 27
    assert frame["right"].notna().all()
    assert [m.blockmodel_path.read_bytes() for m in (left, right)] == before
    if how == "left":
        assert out.geometry.to_metadata_dict() == left.geometry.to_metadata_dict()


@pytest.mark.parametrize("how,count", [("left", 27), ("outer", 54)])
def test_disjoint(tmp_path, how, count):
    left = make_model(tmp_path, "left")
    right = make_model(tmp_path, "right", corner=(13, 13, 13))
    out = ParquetBlockModel.merge(left, right, tmp_path / "out.pbm", how=how)
    frame = assert_canonical(out)
    assert len(frame) == count
    assert frame["right"].isna().sum() == 27


def test_outer_reindexes_left_and_preserves_values(tmp_path):
    left = make_model(tmp_path, "left", corner=(12, 12, 12))
    right = make_model(tmp_path, "right", corner=(10, 10, 10), shape=(4, 4, 4))
    original = pq.read_table(left.blockmodel_path).to_pandas()
    frame = assert_canonical(ParquetBlockModel.merge(
        left, right, tmp_path / "out.pbm", how="outer"
    ))
    matched = frame.merge(original, on="world_id", suffixes=("", "_source"))
    np.testing.assert_array_equal(matched["left"], matched["left_source"])
    assert (matched["block_id"] != matched["block_id_source"]).any()
    assert (matched["i"] != matched["i_source"]).all()
    assert len(frame) == 27 + 64 - 8


def test_rotated_world_origins_and_crs(tmp_path):
    axes = angles_to_axes(axis_azimuth=30)
    world = WorldFrame(
        origin=(100, 100, 100), axis_u=axes[0], axis_v=axes[1], axis_w=axes[2],
        crs=CRSDef("EPSG", 28350),
    )
    right_world = copy.deepcopy(world)
    right_world.origin = tuple(np.asarray(world.origin) + world.rotation_matrix @ np.ones(3))
    left = make_model(tmp_path, "left", world=world)
    right = make_model(tmp_path, "right", world=right_world)
    out = ParquetBlockModel.merge(left, right, tmp_path / "out.pbm", how="outer")
    frame = assert_canonical(out)
    assert len(frame) == 46
    assert out.crs_key == left.crs_key
    assert out.geometry.world == world
    assert out.geometry.local.shape == (4, 4, 4)


def test_sparse_single_axis_preserves_block_size(tmp_path):
    left = make_model(tmp_path, "left", shape=(1, 4, 4), rows=[0, 3, 15])
    right = make_model(tmp_path, "right", shape=(1, 4, 4), corner=(12, 10, 10), rows=[0, 15])
    out = ParquetBlockModel.merge(left, right, tmp_path / "out.pbm", how="outer")
    assert len(assert_canonical(out)) == 5
    assert out.geometry.local.block_size == (1, 1, 1)
    assert out.geometry.local.shape == (3, 4, 4)


def test_automatic_schema_nullability(tmp_path):
    left_schema = DataFrameSchema({"left": Column(float, nullable=False)})
    right_schema = DataFrameSchema({"right": Column(float, nullable=False)})
    left = make_model(tmp_path, "left", schema=left_schema)
    right = make_model(tmp_path, "right", schema=right_schema, corner=(11, 11, 11))
    out = ParquetBlockModel.merge(left, right, tmp_path / "out.pbm", how="outer")
    frame = assert_canonical(out)
    assert out.schema.columns["left"].nullable
    assert out.schema.columns["right"].nullable
    out.schema.validate(frame, lazy=True)
    assert not left_schema.columns["left"].nullable
    assert not right_schema.columns["right"].nullable


@pytest.mark.parametrize(
    "how,empty_side,expected_nullable",
    [
        ("left", None, {"left": False, "right": True}),
        ("left", "left", {"left": False, "right": True}),
        ("outer", None, {"left": True, "right": True}),
        ("outer", "right", {"left": True, "right": True}),
        ("outer", "left", {"left": True, "right": True}),
    ],
)
def test_join_side_schema_nullability_is_unconditional(
    tmp_path, how, empty_side, expected_nullable
):
    left_schema = DataFrameSchema({"left": Column(float, nullable=False)})
    right_schema = DataFrameSchema({"right": Column(float, nullable=False)})
    left = make_model(
        tmp_path,
        "left",
        schema=left_schema,
        rows=[] if empty_side == "left" else None,
    )
    right = make_model(
        tmp_path,
        "right",
        corner=(10, 10, 10) if empty_side is None else (11, 11, 11),
        schema=right_schema,
        rows=[] if empty_side == "right" else None,
    )
    input_bytes = [model.blockmodel_path.read_bytes() for model in (left, right)]

    out = ParquetBlockModel.merge(left, right, tmp_path / "out.pbm", how=how)
    reopened = ParquetBlockModel(out.blockmodel_path)

    assert {
        name: reopened.schema.columns[name].nullable for name in ("left", "right")
    } == expected_nullable
    reopened.schema.validate(pq.read_table(out.blockmodel_path).to_pandas(), lazy=True)
    assert [
        model.blockmodel_path.read_bytes() for model in (left, right)
    ] == input_bytes
    assert not left.schema.columns["left"].nullable
    assert not right.schema.columns["right"].nullable


def test_persisted_attribute_provenance_beats_left_schema_only_column(tmp_path):
    left_schema = DataFrameSchema(
        {
            "left": Column(float, nullable=False),
            "right": Column(
                float,
                nullable=False,
                required=False,
                metadata={"source": "left-schema"},
            ),
            "unused": Column(float, nullable=False, required=False),
        }
    )
    right_schema = DataFrameSchema(
        {"right": Column(float, nullable=False, metadata={"source": "right-schema"})}
    )
    left = make_model(tmp_path, "left", schema=left_schema)
    right = make_model(tmp_path, "right", corner=(10, 10, 10), schema=right_schema)
    source_schema_yaml = [
        ParquetBlockModel._dump_schema_yaml(model.schema) for model in (left, right)
    ]
    source_bytes = [model.blockmodel_path.read_bytes() for model in (left, right)]

    out = ParquetBlockModel.merge(left, right, tmp_path / "out.pbm", how="left")
    reopened = ParquetBlockModel(out.blockmodel_path)
    right_column = reopened.schema.columns["right"]

    assert right_column.nullable
    assert right_column.metadata == {"source": "left-schema"}
    assert not reopened.schema.columns["unused"].nullable
    reopened.schema.validate(pq.read_table(out.blockmodel_path).to_pandas(), lazy=True)
    assert [
        ParquetBlockModel._dump_schema_yaml(model.schema) for model in (left, right)
    ] == source_schema_yaml
    assert [
        model.blockmodel_path.read_bytes() for model in (left, right)
    ] == source_bytes


@pytest.mark.parametrize("dtype", [pd.Int32Dtype(), np.dtype("int32")])
def test_left_join_coerces_right_int32_from_left_embedded_schema(tmp_path, dtype):
    left_schema = DataFrameSchema(
        {
            "left": Column(float, nullable=False),
            "right": Column(dtype, nullable=False, required=False, coerce=True),
        }
    )
    right_schema = DataFrameSchema({"right": Column(dtype, nullable=False, coerce=True)})
    left = make_model(tmp_path, "left", schema=left_schema)
    right = make_model(tmp_path, "right", corner=(11, 11, 11), schema=right_schema)
    before = [model.blockmodel_path.read_bytes() for model in (left, right)]

    out = ParquetBlockModel.merge(left, right, tmp_path / "out.pbm", how="left")
    reopened = ParquetBlockModel(out.blockmodel_path)
    frame = pq.read_table(out.blockmodel_path).to_pandas()

    assert frame["right"].isna().sum() == 19
    assert pq.read_schema(out.blockmodel_path).field("right").type == pa.int32()
    assert reopened.schema.columns["right"].nullable
    assert reopened.schema.columns["right"].coerce
    reopened.schema.validate(frame, lazy=True)
    assert not left.schema.columns["right"].nullable
    assert [model.blockmodel_path.read_bytes() for model in (left, right)] == before


@pytest.mark.parametrize("class_style", [False, True])
def test_merge_preserves_receiving_class(tmp_path, class_style):
    class DerivedBlockModel(ParquetBlockModel):
        pass

    base = make_model(tmp_path, "left")
    left = DerivedBlockModel(base.blockmodel_path)
    right = make_model(tmp_path, "right")
    if class_style:
        out = ParquetBlockModel.merge(left, right, tmp_path / "out.pbm")
    else:
        out = left.merge(other=right, output_path=tmp_path / "out.pbm")
    assert isinstance(out, DerivedBlockModel)
    assert_canonical(out)


def test_outer_join_preserves_nullable_int32_with_embedded_coercing_schema(tmp_path):
    left_schema = DataFrameSchema(
        {"left": Column(pd.Int32Dtype(), nullable=False, coerce=True)},
        coerce=True,
    )
    right_schema = DataFrameSchema(
        {"right": Column(pd.Int32Dtype(), nullable=False, coerce=True)},
        coerce=True,
    )
    left = make_model(tmp_path, "left", schema=left_schema)
    right = make_model(tmp_path, "right", corner=(13, 13, 13), schema=right_schema)
    assert pq.read_schema(left.blockmodel_path).field("left").type == pa.int32()
    assert pq.read_schema(right.blockmodel_path).field("right").type == pa.int32()
    source_bytes = [model.blockmodel_path.read_bytes() for model in (left, right)]

    out = ParquetBlockModel.merge(left, right, tmp_path / "out.pbm", how="outer")
    reopened = ParquetBlockModel(out.blockmodel_path)
    frame = pq.read_table(out.blockmodel_path).to_pandas()

    assert pq.read_schema(out.blockmodel_path).field("left").type == pa.int32()
    assert pq.read_schema(out.blockmodel_path).field("right").type == pa.int32()
    assert frame["left"].isna().sum() == 27
    assert frame["right"].isna().sum() == 27
    assert reopened.schema.columns["left"].nullable
    assert reopened.schema.columns["right"].nullable
    assert reopened.schema.columns["left"].coerce
    assert reopened.schema.columns["right"].coerce
    assert reopened.schema.coerce
    reopened.schema.validate(frame, lazy=True)
    assert [
        model.blockmodel_path.read_bytes() for model in (left, right)
    ] == source_bytes


@pytest.mark.parametrize("dtype,values", [
    (np.dtype("int32"), [1, 2, 3]),
    (np.dtype("int64"), [1, 2, 3]),
    (np.dtype("uint32"), [1, 2, 3]),
    (np.dtype("bool"), [True, False, True]),
])
def test_nullable_integer_and_boolean_attributes(tmp_path, dtype, values):
    left = make_model(tmp_path, "left", shape=(3, 1, 1))
    right = make_model(tmp_path, "right", shape=(3, 1, 1), corner=(11, 10, 10))
    frame = pq.read_table(right.blockmodel_path).to_pandas()
    frame["right"] = pd.Series(values, dtype=dtype)
    right.write(frame)
    right.schema = DataFrameSchema({"right": Column(dtype, nullable=False)})
    out = ParquetBlockModel.merge(left, right, tmp_path / "out.pbm", how="outer")
    frame = assert_canonical(out)
    out.schema.validate(frame, lazy=True)
    assert frame["right"].isna().sum() == 1
    assert out.read(index=None)["right"].isna().sum() == 1
    assert out.schema.columns["right"].nullable


@pytest.mark.parametrize("dtype,values", [
    (np.dtype("int32"), [1, 2, 3]),
    (np.dtype("uint32"), [1, 2, 3]),
    (np.dtype("bool"), [True, False, True]),
])
def test_nullable_numpy_dtype_with_schema_coercion(tmp_path, dtype, values):
    left = make_model(tmp_path, "left", shape=(3, 1, 1))
    right = make_model(tmp_path, "right", shape=(3, 1, 1), corner=(11, 10, 10))
    frame = pq.read_table(right.blockmodel_path).to_pandas()
    frame["right"] = pd.Series(values, dtype=dtype)
    right.write(frame)
    right.schema = DataFrameSchema({"right": Column(dtype, nullable=False, coerce=True)})

    out = ParquetBlockModel.merge(left, right, tmp_path / "out.pbm", how="left")
    frame = assert_canonical(out)
    assert frame["right"].isna().sum() == 1
    assert out.schema.columns["right"].nullable
    assert out.schema.columns["right"].coerce
    out.schema.validate(frame, lazy=True)


def test_one_schema_and_partial_strict_filter_preserve_all_attributes(tmp_path):
    left = make_model(tmp_path, "left")
    right = make_model(tmp_path, "right", corner=(11, 11, 11))
    right.schema = DataFrameSchema({"right": Column(float)}, strict="filter")
    out = ParquetBlockModel.merge(left, right, tmp_path / "out.pbm")
    assert set(out.attributes) == {"left", "right"}
    frame = assert_canonical(out)
    out.schema.validate(frame, lazy=True)
    assert right.schema.strict == "filter"


def test_explicit_schema_can_filter_attributes(tmp_path):
    left = make_model(tmp_path, "left")
    right = make_model(tmp_path, "right")
    schema = DataFrameSchema({"right": Column(float)}, strict="filter")
    out = ParquetBlockModel.merge(left, right, tmp_path / "out.pbm", schema=schema)
    assert set(out.attributes) == {"right"}
    assert_canonical(out)


def test_explicit_schema_is_validated_atomically(tmp_path):
    left = make_model(tmp_path, "left")
    right = make_model(tmp_path, "right", corner=(13, 13, 13))
    path = tmp_path / "out.pbm"
    schema = DataFrameSchema({"right": Column(float, nullable=False)})
    with pytest.raises(SchemaErrors):
        ParquetBlockModel.merge(left, right, path, schema=schema)
    assert not path.exists()
    assert not list(tmp_path.glob(".pbm-merge-*"))
    schema.columns["right"].nullable = True
    out = ParquetBlockModel.merge(left, right, path, schema=schema)
    assert_canonical(out)
    assert set(out.schema.columns) == {"right"}


@pytest.mark.parametrize("schema_as_yaml", [False, True])
def test_explicit_schema_nullability_is_unchanged_and_failure_is_atomic(
    tmp_path, schema_as_yaml
):
    left = make_model(tmp_path, "left")
    right = make_model(tmp_path, "right", corner=(13, 13, 13))
    schema = DataFrameSchema({"right": Column(float, nullable=False)})
    schema_yaml = ParquetBlockModel._dump_schema_yaml(schema)
    schema_path = tmp_path / "explicit-schema.yaml"
    schema_path.write_text(schema_yaml, encoding="utf-8")
    source_bytes = [model.blockmodel_path.read_bytes() for model in (left, right)]
    output_path = tmp_path / "out.pbm"

    with pytest.raises(SchemaErrors):
        ParquetBlockModel.merge(
            left,
            right,
            output_path,
            schema=schema_path if schema_as_yaml else schema,
        )

    assert not output_path.exists()
    assert not list(tmp_path.glob(".pbm-merge-*"))
    assert not schema.columns["right"].nullable
    assert ParquetBlockModel._dump_schema_yaml(schema) == schema_yaml
    assert schema_path.read_text(encoding="utf-8") == schema_yaml
    assert [
        model.blockmodel_path.read_bytes() for model in (left, right)
    ] == source_bytes


def test_non_join_side_nulls_fail_without_relaxing_inherited_schema(tmp_path):
    schema = DataFrameSchema(
        {"left": Column(float, nullable=False)},
    )
    left = make_model(tmp_path, "left", schema=schema)
    table = pq.read_table(left.blockmodel_path)
    values = table["left"].to_pylist()
    values[0] = None
    table = table.set_column(
        table.schema.get_field_index("left"),
        "left",
        pa.array(values, type=pa.float64()),
    )
    pq.write_table(table, left.blockmodel_path)
    left = ParquetBlockModel(left.blockmodel_path)
    right = make_model(
        tmp_path,
        "right",
        corner=(11, 11, 11),
        schema=DataFrameSchema({"right": Column(float, nullable=False)}),
    )
    output_path = tmp_path / "out.pbm"

    with pytest.raises(SchemaErrors):
        ParquetBlockModel.merge(left, right, output_path, how="left")

    assert not output_path.exists()
    assert not list(tmp_path.glob(".pbm-merge-*"))
    assert not left.schema.columns["left"].nullable


def test_schema_checks_are_not_silently_discarded(tmp_path):
    from pandera.pandas import Check

    left = make_model(tmp_path, "left")
    right = make_model(tmp_path, "right")
    right.schema = DataFrameSchema({"right": Column(float, Check.lt(0))})
    with pytest.raises(SchemaErrors):
        ParquetBlockModel.merge(left, right, tmp_path / "out.pbm")
    assert not (tmp_path / "out.pbm").exists()


def test_duplicate_attributes_rejected_before_data_reads(tmp_path, monkeypatch):
    left = make_model(tmp_path, "left")
    right = ParquetBlockModel(left.blockmodel_path)
    def unexpected_read(*args, **kwargs):
        pytest.fail("Duplicate guard must precede data reads")
    monkeypatch.setattr(pq, "read_table", unexpected_read)
    with pytest.raises(ValueError, match="Duplicate attribute.*left"):
        ParquetBlockModel.merge(left, right, tmp_path / "out.pbm")
    assert not (tmp_path / "out.pbm").exists()


@pytest.mark.parametrize("condition,message", [
    ("how", "how must be"),
    ("size", "Block size mismatch"),
    ("corner", "misalignment"),
    ("origin", "misalignment"),
    ("axes", "orientation mismatch"),
    ("crs", "different CRS"),
    ("encoding", "incompatible world_id encodings"),
    ("extension", "extension"),
    ("input_path", "differ"),
    ("exists", "already exists"),
])
def test_guards(tmp_path, condition, message):
    left = make_model(tmp_path, "left")
    right = make_model(tmp_path, "right")
    path = tmp_path / "out.pbm"
    kwargs = {}
    if condition == "how":
        kwargs["how"] = "inner"
    elif condition == "size":
        right.geometry.local.block_size = (2, 2, 2)
    elif condition == "corner":
        right.geometry.local.corner = (10.2, 10, 10)
    elif condition == "origin":
        right.geometry.world.origin = (0.2, 0, 0)
    elif condition == "axes":
        right.geometry.world.axis_u = (0, 1, 0)
    elif condition == "crs":
        right.geometry.world.crs = CRSDef("EPSG", 28350)
    elif condition == "encoding":
        right.geometry.world_id_encoding = {"quantization": {"scale": 100}}
    elif condition == "extension":
        path = tmp_path / "out.parquet"
    elif condition == "input_path":
        path = left.blockmodel_path
    elif condition == "exists":
        path.write_bytes(b"do not replace")
    with pytest.raises((ValueError, FileExistsError), match=message):
        ParquetBlockModel.merge(left, right, path, **kwargs)
    if condition == "exists":
        assert path.read_bytes() == b"do not replace"


def test_encoding_collision_rejected(tmp_path):
    left = make_model(tmp_path, "left", corner=(10, 10, 10), size=(0.01, 1, 1))
    right = make_model(tmp_path, "right", corner=(10, 10, 10), size=(0.01, 1, 1))
    with pytest.raises(ValueError, match="Duplicate world_id"):
        ParquetBlockModel.merge(left, right, tmp_path / "out.pbm")


def test_cross_input_encoding_collision_rejected(tmp_path):
    left = make_model(tmp_path, "left", size=(0.01, 1, 1), shape=(1, 2, 2))
    right = make_model(tmp_path, "right", corner=(10.01, 10, 10),
                       size=(0.01, 1, 1), shape=(1, 2, 2))
    with pytest.raises(ValueError, match="world_id collision"):
        ParquetBlockModel.merge(left, right, tmp_path / "out.pbm")


def test_missing_world_id_does_not_mutate_input(tmp_path):
    left = make_model(tmp_path, "left")
    right = make_model(tmp_path, "right")
    table = pq.read_table(right.blockmodel_path).drop(["world_id"])
    pq.write_table(table, right.blockmodel_path)
    right = ParquetBlockModel(right.blockmodel_path)
    before = right.blockmodel_path.read_bytes()
    out = ParquetBlockModel.merge(left, right, tmp_path / "out.pbm")
    assert_canonical(out)
    assert right.blockmodel_path.read_bytes() == before


def test_invalid_world_id_rejected(tmp_path):
    left = make_model(tmp_path, "left")
    right = make_model(tmp_path, "right")
    table = pq.read_table(right.blockmodel_path)
    index = table.schema.get_field_index("world_id")
    table = table.set_column(index, "world_id", pa.array(np.zeros(table.num_rows, dtype=np.int64)))
    pq.write_table(table, right.blockmodel_path)
    with pytest.raises(ValueError, match="inconsistent"):
        ParquetBlockModel.merge(left, right, tmp_path / "out.pbm")


def test_schema_path_and_compression(tmp_path):
    left = make_model(tmp_path, "left")
    right = make_model(tmp_path, "right")
    schema = DataFrameSchema({"right": Column(float)})
    path = tmp_path / "schema.yaml"
    path.write_text(ParquetBlockModel._dump_schema_yaml(schema), encoding="utf-8")
    out = ParquetBlockModel.merge(
        left, right, tmp_path / "out.pbm", schema=path, compression=3,
    )
    assert_canonical(out)
    assert set(out.schema.columns) == {"right"}
    metadata = pq.read_metadata(out.blockmodel_path)
    assert metadata.row_group(0).column(0).compression == "ZSTD"


def test_attribute_names_do_not_collide_with_internal_join_columns(tmp_path):
    left = make_model(tmp_path, "x_right")
    right = make_model(tmp_path, "y_left", corner=(11, 11, 11))
    out = ParquetBlockModel.merge(left, right, tmp_path / "out.pbm", how="outer")
    assert set(out.attributes) == {"x_right", "y_left"}
    frame = assert_canonical(out)
    assert frame["x_right"].notna().sum() == 27
    assert frame["y_left"].notna().sum() == 27


@pytest.mark.parametrize("how", ["left", "outer"])
def test_attribute_values_match_world_ids(tmp_path, how):
    left = make_model(tmp_path, "left")
    right = make_model(tmp_path, "right", corner=(11, 11, 11))
    ldf, rdf = [pq.read_table(m.blockmodel_path).to_pandas() for m in (left, right)]
    expected = ldf[["world_id", "left"]].merge(rdf[["world_id", "right"]], on="world_id", how=how)
    out = ParquetBlockModel.merge(left, right, tmp_path / "out.pbm", how=how)
    actual = assert_canonical(out)[["world_id", "left", "right"]]
    pd.testing.assert_frame_equal(
        actual.sort_values("world_id").reset_index(drop=True),
        expected.sort_values("world_id").reset_index(drop=True),
    )


@pytest.mark.parametrize("empty_side", ["left", "right", "both"])
@pytest.mark.parametrize("how", ["left", "outer"])
def test_empty_models(tmp_path, empty_side, how):
    left = make_model(tmp_path, "left", rows=[] if empty_side in {"left", "both"} else None)
    right = make_model(tmp_path, "right", rows=[] if empty_side in {"right", "both"} else None)
    if how == "outer" and empty_side == "both":
        with pytest.raises(ValueError, match="two empty models"):
            ParquetBlockModel.merge(left, right, tmp_path / "out.pbm", how=how)
    else:
        out = ParquetBlockModel.merge(left, right, tmp_path / "out.pbm", how=how)
        expected_rows = 0 if how == "left" and empty_side in {"left", "both"} else 27
        assert len(assert_canonical(out)) == expected_rows


def test_overprint_sparse_null_and_missing_columns(tmp_path):
    left = make_model(tmp_path, "left", shape=(4, 1, 1))
    right = make_model(tmp_path, "right", shape=(4, 1, 1), corner=(11, 10, 10), rows=[0, 2, 3])
    left_table = pq.read_table(left.blockmodel_path)
    left_table = left_table.append_column("untouched", pa.array([10, 11, 12, 13]))
    pq.write_table(left_table, left.blockmodel_path)
    left = ParquetBlockModel(left.blockmodel_path)
    right_table = pq.read_table(right.blockmodel_path)
    index = right_table.schema.get_field_index("right")
    right_table = right_table.set_column(index, "left", pa.array([100.0, None, 300.0]))
    pq.write_table(right_table, right.blockmodel_path)
    right = ParquetBlockModel(right.blockmodel_path)
    before = [m.blockmodel_path.read_bytes() for m in (left, right)]

    out = left.overprint(right, tmp_path / "out.pbm", columns=["left", "untouched"])
    frame = assert_canonical(out)
    assert frame["left"].iloc[:3].tolist() == [0.0, 100.0, 2.0]
    assert pd.isna(frame["left"].iloc[3])
    assert frame["untouched"].tolist() == [10, 11, 12, 13]
    assert out.geometry.to_metadata_dict() == left.geometry.to_metadata_dict()
    assert [m.blockmodel_path.read_bytes() for m in (left, right)] == before


@pytest.mark.parametrize("nullable", [False, True])
def test_overprint_preserves_schema_nullability(tmp_path, nullable):
    schema = DataFrameSchema({"left": Column(float, nullable=nullable)})
    left = make_model(tmp_path, "left", shape=(2, 1, 1), schema=schema)
    right = make_model(tmp_path, "right", shape=(2, 1, 1))
    table = pq.read_table(right.blockmodel_path)
    table = table.set_column(table.schema.get_field_index("right"), "left", pa.array([None, 42.0]))
    pq.write_table(table, right.blockmodel_path)
    right = ParquetBlockModel(right.blockmodel_path)
    before = [m.blockmodel_path.read_bytes() for m in (left, right)]
    destination = tmp_path / "out.pbm"

    if not nullable:
        with pytest.raises(SchemaErrors):
            left.overprint(right, destination)
        assert not destination.exists()
        assert not list(tmp_path.glob(".pbm-overprint-*"))
    else:
        out = left.overprint(right, destination)
        assert out.schema.columns["left"].nullable
        values = pq.read_table(destination)["left"].to_pylist()
        assert values == [None, 42.0]
        assert out.validate()
    assert left.schema.columns["left"].nullable == nullable
    assert [m.blockmodel_path.read_bytes() for m in (left, right)] == before


@pytest.mark.parametrize(
    "arrow_type,pandas_dtype,left_values,right_values",
    [
        (pa.int32(), pd.Int32Dtype(), [1, 2], [None, 7]),
        (pa.uint64(), pd.UInt64Dtype(), [2**63 + 1, 2], [None, 2**63 + 3]),
        (pa.bool_(), pd.BooleanDtype(), [True, False], [None, True]),
    ],
)
def test_overprint_validates_nullable_extension_schema(
    tmp_path, arrow_type, pandas_dtype, left_values, right_values
):
    schema = DataFrameSchema({"left": Column(pandas_dtype, nullable=True)})
    left = make_model(tmp_path, "left", shape=(2, 1, 1))
    right = make_model(tmp_path, "right", shape=(2, 1, 1))
    for model, column, values in ((left, "left", left_values), (right, "right", right_values)):
        table = pq.read_table(model.blockmodel_path)
        table = table.set_column(
            table.schema.get_field_index(column), "left", pa.array(values, type=arrow_type)
        )
        pq.write_table(table, model.blockmodel_path)
    left = ParquetBlockModel(left.blockmodel_path, schema=schema)
    right = ParquetBlockModel(right.blockmodel_path)

    out = left.overprint(right, tmp_path / "out.pbm")
    assert pq.read_table(out.blockmodel_path)["left"].to_pylist() == right_values
    assert out.validate()
    assert out.schema.columns["left"].nullable


def test_overprint_rejects_null_with_non_nullable_extension_schema(tmp_path):
    schema = DataFrameSchema({"left": Column(pd.Int32Dtype(), nullable=False)})
    left = make_model(tmp_path, "left", shape=(2, 1, 1))
    right = make_model(tmp_path, "right", shape=(2, 1, 1))
    for model, column, values in ((left, "left", [1, 2]), (right, "right", [None, 3])):
        table = pq.read_table(model.blockmodel_path)
        table = table.set_column(
            table.schema.get_field_index(column), "left", pa.array(values, type=pa.int32())
        )
        pq.write_table(table, model.blockmodel_path)
    left = ParquetBlockModel(left.blockmodel_path, schema=schema)
    right = ParquetBlockModel(right.blockmodel_path)
    output = tmp_path / "out.pbm"
    with pytest.raises(SchemaErrors):
        left.overprint(right, output)
    assert not output.exists()
    assert not left.schema.columns["left"].nullable


def test_overprint_validates_unique_constraint_across_batches(tmp_path, monkeypatch):
    schema = DataFrameSchema({"left": Column(float, unique=True)})
    left = make_model(tmp_path, "left", shape=(2, 1, 1), schema=schema)
    right = make_model(tmp_path, "right", shape=(2, 1, 1))
    table = pq.read_table(right.blockmodel_path)
    table = table.set_column(table.schema.get_field_index("right"), "left", pa.array([3.0, 3.0]))
    pq.write_table(table, right.blockmodel_path)
    right = ParquetBlockModel(right.blockmodel_path)
    before = [model.blockmodel_path.read_bytes() for model in (left, right)]
    original_iter_batches = ParquetBlockModel._iter_batches

    def single_row_batches(model, columns, batch_size=1_000_000):
        return original_iter_batches(model, columns, batch_size=1)

    monkeypatch.setattr(ParquetBlockModel, "_iter_batches", single_row_batches)
    output = tmp_path / "out.pbm"
    with pytest.raises(SchemaErrors):
        left.overprint(right, output)
    assert not output.exists()
    assert [model.blockmodel_path.read_bytes() for model in (left, right)] == before


@pytest.mark.parametrize("dtype,values", [
    (pa.int32(), [None, 7]),
    (pa.bool_(), [None, True]),
    (pa.string(), [None, "new"]),
])
def test_overprint_preserves_arrow_types(tmp_path, dtype, values):
    left = make_model(tmp_path, "left", shape=(2, 1, 1))
    right = make_model(tmp_path, "right", shape=(2, 1, 1))
    for model, column, data in (
        (left, "left", [1, 0] if pa.types.is_integer(dtype) else
         [False, True] if pa.types.is_boolean(dtype) else ["old", "old"]),
        (right, "right", values),
    ):
        table = pq.read_table(model.blockmodel_path)
        table = table.set_column(table.schema.get_field_index(column), "left", pa.array(data, type=dtype))
        pq.write_table(table, model.blockmodel_path)
    left, right = (ParquetBlockModel(model.blockmodel_path) for model in (left, right))
    out = left.overprint(right, tmp_path / "out.pbm")
    table = pq.read_table(out.blockmodel_path)
    assert table.schema.field("left").type == dtype
    assert table["left"].to_pylist() == values


def test_overprint_rejects_schema_checks_atomically(tmp_path):
    from pandera.pandas import Check

    left = make_model(tmp_path, "left", schema=DataFrameSchema({"left": Column(float, Check.ge(0))}))
    right = make_model(tmp_path, "right")
    table = pq.read_table(right.blockmodel_path)
    table = table.set_column(table.schema.get_field_index("right"), "left", pa.array([-1.0] * len(table)))
    pq.write_table(table, right.blockmodel_path)
    right = ParquetBlockModel(right.blockmodel_path)
    with pytest.raises(SchemaErrors):
        left.overprint(right, tmp_path / "out.pbm")
    assert not (tmp_path / "out.pbm").exists()


def test_overprint_guards_and_disjoint(tmp_path):
    left = make_model(tmp_path, "left")
    right = make_model(tmp_path, "right", corner=(13, 13, 13))
    out = left.overprint(right, tmp_path / "out.pbm")
    assert pq.read_table(out.blockmodel_path).equals(pq.read_table(left.blockmodel_path))
    with pytest.raises(ValueError, match="persisted left attributes"):
        left.overprint(right, tmp_path / "invalid.pbm", columns=["right"])
    with pytest.raises(ValueError, match="persisted left attributes"):
        left.overprint(right, tmp_path / "invalid.pbm", columns=["world_id"])
    with pytest.raises(FileExistsError):
        left.overprint(right, tmp_path / "out.pbm")
    with pytest.raises(ValueError, match="differ"):
        left.overprint(right, left.blockmodel_path)
    right.geometry.local.block_size = (2, 2, 2)
    with pytest.raises(ValueError, match="Block size mismatch"):
        left.overprint(right, tmp_path / "invalid.pbm")


def test_overprint_selects_only_requested_columns(tmp_path):
    left = make_model(tmp_path, "left", shape=(2, 1, 1))
    right = make_model(tmp_path, "right", shape=(2, 1, 1))
    for model, column in ((left, "left"), (right, "right")):
        table = pq.read_table(model.blockmodel_path)
        if column == "right":
            index = table.schema.get_field_index("right")
            table = table.set_column(index, "left", table["right"])
        table = table.append_column("second", pa.array([8.0, 9.0] if column == "right" else [3.0, 4.0]))
        if column == "right":
            table = table.append_column("source_only", pa.array([1, 2]))
        pq.write_table(table, model.blockmodel_path)
    left, right = (ParquetBlockModel(model.blockmodel_path) for model in (left, right))
    out = left.overprint(right, tmp_path / "out.pbm", columns=["second"])
    table = pq.read_table(out.blockmodel_path)
    assert table["left"].to_pylist() == [0.0, 1.0]
    assert table["second"].to_pylist() == [8.0, 9.0]
    assert "source_only" not in table.column_names


@pytest.mark.parametrize("empty_side", ["left", "right", "both"])
def test_overprint_empty_models(tmp_path, empty_side):
    left = make_model(tmp_path, "left", rows=[] if empty_side in {"left", "both"} else None)
    right = make_model(tmp_path, "right", rows=[] if empty_side in {"right", "both"} else None)
    table = pq.read_table(right.blockmodel_path)
    index = table.schema.get_field_index("right")
    table = table.set_column(index, "left", table["right"])
    pq.write_table(table, right.blockmodel_path)
    right = ParquetBlockModel(right.blockmodel_path)
    out = left.overprint(right, tmp_path / "out.pbm")
    assert pq.read_table(out.blockmodel_path).equals(pq.read_table(left.blockmodel_path))


def test_overprint_rejects_world_id_collision(tmp_path):
    left = make_model(tmp_path, "left", size=(0.01, 1, 1), shape=(1, 2, 2))
    right = make_model(tmp_path, "right", corner=(10.01, 10, 10),
                       size=(0.01, 1, 1), shape=(1, 2, 2))
    with pytest.raises(ValueError, match="world_id collision"):
        left.overprint(right, tmp_path / "out.pbm")
    assert not (tmp_path / "out.pbm").exists()


def test_overprint_categorical_replacements(tmp_path):
    left = make_model(tmp_path, "left", shape=(3, 1, 1))
    right = make_model(tmp_path, "right", shape=(2, 1, 1), corner=(11, 10, 10))
    for model, name, values in ((left, "left", ["a", "a", "b"]), (right, "right", ["c", None])):
        table = pq.read_table(model.blockmodel_path)
        table = table.set_column(table.schema.get_field_index(name), "left",
                                 pa.array(values).dictionary_encode())
        pq.write_table(table, model.blockmodel_path)
    left, right = (ParquetBlockModel(model.blockmodel_path) for model in (left, right))
    out = left.overprint(right, tmp_path / "out.pbm")
    assert pq.read_table(out.blockmodel_path)["left"].to_pylist() == ["a", "c", None]


def test_overprint_source_without_world_id(tmp_path):
    left = make_model(tmp_path, "left", shape=(2, 1, 1))
    right = make_model(tmp_path, "right", shape=(2, 1, 1))
    table = pq.read_table(right.blockmodel_path).drop(["world_id"])
    table = table.set_column(table.schema.get_field_index("right"), "left", pa.array([4.0, 5.0]))
    pq.write_table(table, right.blockmodel_path)
    right = ParquetBlockModel(right.blockmodel_path)
    before = right.blockmodel_path.read_bytes()
    out = left.overprint(right, tmp_path / "out.pbm")
    assert pq.read_table(out.blockmodel_path)["left"].to_pylist() == [4.0, 5.0]
    assert right.blockmodel_path.read_bytes() == before


def test_overprint_rejects_unrepresentable_values(tmp_path):
    left = make_model(tmp_path, "left", shape=(2, 1, 1))
    right = make_model(tmp_path, "right", shape=(2, 1, 1))
    for model, column, values in ((left, "left", [1, 2]), (right, "right", [3, 999])):
        table = pq.read_table(model.blockmodel_path)
        dtype = pa.int8() if column == "left" else pa.int64()
        table = table.set_column(table.schema.get_field_index(column), "left", pa.array(values, type=dtype))
        pq.write_table(table, model.blockmodel_path)
    left, right = (ParquetBlockModel(model.blockmodel_path) for model in (left, right))
    with pytest.raises(ValueError, match="left column's type"):
        left.overprint(right, tmp_path / "out.pbm")
    assert not (tmp_path / "out.pbm").exists()


def test_overprint_rejects_float_precision_loss(tmp_path):
    left = make_model(tmp_path, "left", shape=(1, 1, 1))
    right = make_model(tmp_path, "right", shape=(1, 1, 1))
    for model, column, values, dtype in (
        (left, "left", [1.0], pa.float32()),
        (right, "right", [1.234567890123], pa.float64()),
    ):
        table = pq.read_table(model.blockmodel_path)
        table = table.set_column(table.schema.get_field_index(column), "left", pa.array(values, type=dtype))
        pq.write_table(table, model.blockmodel_path)
    left, right = (ParquetBlockModel(model.blockmodel_path) for model in (left, right))
    with pytest.raises(ValueError, match="losing precision"):
        left.overprint(right, tmp_path / "out.pbm")
    assert not (tmp_path / "out.pbm").exists()
