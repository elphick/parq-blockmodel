"""Focused tests for calculated-column reporting."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import pyarrow.parquet as pq

import parq_blockmodel.blockmodel as blockmodel_module
from parq_blockmodel import ParquetBlockModel
from parq_blockmodel.reporting import BlockModelReport
from parq_blockmodel.utils.demo_block_model import create_demo_blockmodel


class ReadingProfileReport:
    """Read the report parquet during profiling and provide a saveable report."""

    HTML = "<html><body>calculated report</body></html>"
    observed_path: Path | None = None
    observed_data: pd.DataFrame | None = None
    observed_columns: list[str] | None = None

    def __init__(
        self,
        parquet_path,
        columns=None,
        batch_size=1,
        show_progress=True,
        title="",
        dataset_metadata=None,
        column_descriptions=None,
    ):
        self.parquet_path = Path(parquet_path)
        self.columns = list(columns) if columns is not None else None
        self.batch_size = batch_size
        self.column_descriptions = column_descriptions
        self.report = SimpleNamespace(
            config=SimpleNamespace(
                html=SimpleNamespace(style=SimpleNamespace(logo=False))
            )
        )

    def profile(self):
        type(self).observed_path = self.parquet_path
        assert self.parquet_path.exists()
        table = pq.read_table(self.parquet_path, columns=self.columns)
        type(self).observed_data = table.to_pandas()
        type(self).observed_columns = list(table.column_names)
        return self

    def save_html(self, output_html: Path) -> None:
        Path(output_html).write_text(self.HTML, encoding="utf-8")

    def to_html(self) -> str:
        return self.HTML

    def show(self, notebook: bool = False):
        return None


def _calculated_schema():
    pytest.importorskip("pandera.pandas", reason="pandera not installed")
    pytest.importorskip("df_eval", reason="df-eval not installed")
    from pandera.pandas import Column, DataFrameSchema

    return DataFrameSchema(
        columns={
            "density": Column(float, coerce=True, nullable=True),
            "grade": Column(float, coerce=True, nullable=True),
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


def _calculated_model(tmp_path, name="report_calculated"):
    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = np.arange(len(df), dtype=float) + 2.0
    df["grade"] = np.linspace(0.1, 0.8, len(df))
    return ParquetBlockModel.from_dataframe(
        df[["density", "grade"]],
        filename=tmp_path / f"{name}.parquet",
        schema=_calculated_schema(),
    )


def _patch_profile(monkeypatch, profile_class=ReadingProfileReport):
    profile_class.observed_path = None
    profile_class.observed_data = None
    profile_class.observed_columns = None
    monkeypatch.setattr(blockmodel_module, "ParquetProfileReport", profile_class)


def _plain_model(tmp_path, name="report_plain", with_volume=False):
    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["depth"] = np.arange(len(df), dtype=float)
    if with_volume:
        df["volume"] = 17.0
    columns = ["depth", "volume"] if with_volume else ["depth"]
    return ParquetBlockModel.from_dataframe(
        df[columns],
        filename=tmp_path / f"{name}.parquet",
    )


def test_default_report_keeps_persisted_columns_and_does_not_materialize(
    tmp_path, monkeypatch
):
    pbm = _calculated_model(tmp_path)
    _patch_profile(monkeypatch)
    read_calls = []
    original_read = pbm.read

    def tracked_read(*args, **kwargs):
        read_calls.append((args, kwargs))
        return original_read(*args, **kwargs)

    monkeypatch.setattr(pbm, "read", tracked_read)
    report = pbm.create_report(show_progress=False, write_html=False)

    assert isinstance(report, BlockModelReport)
    assert report.columns == pbm.columns
    assert read_calls == []
    assert ReadingProfileReport.observed_path == pbm.blockmodel_path
    assert ReadingProfileReport.observed_columns == pbm.columns


def test_calculated_default_excludes_positions_and_profiles_real_values(
    tmp_path, monkeypatch
):
    pbm = _calculated_model(tmp_path)
    _patch_profile(monkeypatch)
    read_calls = []
    original_read = pbm.read

    def tracked_read(*args, **kwargs):
        read_calls.append(kwargs.copy())
        return original_read(*args, **kwargs)

    monkeypatch.setattr(pbm, "read", tracked_read)
    report = pbm.create_report(include_calculated=True, write_html=False)

    expected_columns = [
        column
        for column in pbm.available_columns
        if column not in pbm.POSITION_COLUMNS
    ]
    assert report.columns == expected_columns
    assert len(read_calls) == 1
    assert read_calls[0]["index"] is None
    assert read_calls[0]["include_calculated"] is True
    assert read_calls[0]["columns"] == expected_columns
    assert ReadingProfileReport.observed_path != pbm.blockmodel_path
    assert set(ReadingProfileReport.observed_columns) == set(expected_columns)
    observed = ReadingProfileReport.observed_data
    assert observed is not None
    np.testing.assert_allclose(
        observed["tonnes"], observed["density"] * observed["volume"]
    )
    np.testing.assert_allclose(
        observed["contained_metal"], observed["tonnes"] * observed["grade"]
    )


def test_include_special_adds_positions_only_for_implicit_selection(
    tmp_path, monkeypatch
):
    pbm = _calculated_model(tmp_path)
    _patch_profile(monkeypatch)

    report = pbm.create_report(
        include_calculated=True,
        include_special=True,
        write_html=False,
    )

    assert report.columns == pbm.available_columns
    assert pbm.POSITION_COLUMNS.intersection(report.columns)


@pytest.mark.parametrize("include_special", [False, True])
def test_explicit_columns_override_special_selection_and_preserve_order(
    tmp_path, monkeypatch, include_special
):
    pbm = _calculated_model(tmp_path)
    _patch_profile(monkeypatch)
    selected = ["contained_metal", "x", "tonnes", "grade"]

    report = pbm.create_report(
        columns=selected,
        include_calculated=True,
        include_special=include_special,
        write_html=False,
    )

    assert report.columns == selected
    assert ReadingProfileReport.observed_columns == selected
    observed = ReadingProfileReport.observed_data
    assert observed is not None
    np.testing.assert_allclose(
        observed["contained_metal"], observed["tonnes"] * observed["grade"]
    )


def test_calculated_descriptions_are_prefixed_with_and_without_schema_text(
    tmp_path, monkeypatch
):
    pytest.importorskip("pandera.pandas", reason="pandera not installed")
    from pandera.pandas import Column, DataFrameSchema

    pbm = _calculated_model(tmp_path)
    pbm.schema = DataFrameSchema(
        columns={
            **pbm.schema.columns,
            "tonnes": Column(
                float,
                nullable=True,
                required=False,
                metadata={
                    "df-eval": {"expr": "density * volume"},
                    "title": "Tonnes",
                    "description": "Calculated mass.",
                },
            ),
        },
        strict=False,
    )
    pbm.schema.columns["tonnes"].title = "Tonnes"
    pbm.schema.columns["tonnes"].description = "Calculated mass."
    _patch_profile(monkeypatch)
    report = pbm.create_report(
        columns=["tonnes", "contained_metal"],
        include_calculated=True,
        write_html=False,
    )

    assert isinstance(report, BlockModelReport)
    descriptions = report.raw_report.column_descriptions
    assert descriptions["tonnes"].startswith("(𝑓𝑥)")
    assert "Tonnes" in descriptions["tonnes"]
    assert descriptions["contained_metal"].startswith("(𝑓𝑥)")

    # A missing schema description must not suppress the calculated marker.
    pbm.schema = DataFrameSchema(
        columns={
            "density": Column(float, nullable=True),
            "tonnes": Column(
                float,
                nullable=True,
                required=False,
                metadata={"df-eval": {"expr": "density * volume"}},
            ),
        },
        strict=False,
    )
    _patch_profile(monkeypatch)
    report_without_schema_text = pbm.create_report(
        columns=["tonnes"],
        include_calculated=True,
        write_html=False,
    )
    descriptions = report_without_schema_text.raw_report.column_descriptions
    assert descriptions["tonnes"].startswith("(𝑓𝑥)")


def test_explicit_persisted_selection_does_not_create_temporary_parquet(
    tmp_path, monkeypatch
):
    pbm = _calculated_model(tmp_path)
    _patch_profile(monkeypatch)
    report = pbm.create_report(
        columns=["grade", "density"],
        include_calculated=True,
        write_html=False,
    )

    assert report.columns == ["grade", "density"]
    assert ReadingProfileReport.observed_path == pbm.blockmodel_path


def test_include_special_alone_preserves_default_report(tmp_path, monkeypatch):
    pbm = _plain_model(tmp_path)
    _patch_profile(monkeypatch)

    report = pbm.create_report(include_special=True, write_html=False)

    assert report.columns == pbm.columns
    assert ReadingProfileReport.observed_path == pbm.blockmodel_path


def test_intrinsic_volume_is_available_without_schema(tmp_path, monkeypatch):
    pbm = _plain_model(tmp_path)
    _patch_profile(monkeypatch)

    report = pbm.create_report(include_calculated=True, write_html=False)

    assert "volume" in report.columns
    observed = ReadingProfileReport.observed_data
    assert observed is not None
    np.testing.assert_allclose(observed["volume"], np.ones(len(observed)))


def test_report_descriptions_do_not_mark_persisted_name_collision(
    tmp_path, monkeypatch
):
    pbm = _plain_model(tmp_path, with_volume=True)
    _patch_profile(monkeypatch)

    report = pbm.create_report(
        columns=["volume"],
        include_calculated=True,
        write_html=False,
    )

    assert report.columns == ["volume"]
    assert ReadingProfileReport.observed_path == pbm.blockmodel_path
    descriptions = report.raw_report.column_descriptions
    assert descriptions is None or not descriptions.get("volume", "").startswith("(𝑓𝑥)")
    np.testing.assert_allclose(ReadingProfileReport.observed_data["volume"], 17.0)


def test_unknown_explicit_column_raises(tmp_path, monkeypatch):
    pbm = _calculated_model(tmp_path)
    _patch_profile(monkeypatch)

    with pytest.raises(
        ValueError, match="neither on-disk nor defined|not found|unknown"
    ):
        pbm.create_report(
            columns=["not_a_column"],
            include_calculated=True,
            write_html=False,
        )


def test_lookup_calculation_uses_engine_initializer_during_report_materialization(
    tmp_path, monkeypatch
):
    pytest.importorskip("pandera.pandas", reason="pandera not installed")
    pytest.importorskip("df_eval", reason="df-eval not installed")
    from df_eval import DictResolver
    from pandera.pandas import Column, DataFrameSchema

    df = create_demo_blockmodel(shape=(2, 2, 2)).set_index(["x", "y", "z"])
    df["density"] = 2.5
    schema = DataFrameSchema(
        columns={
            "density": Column(float, coerce=True, nullable=True),
            "density_name": Column(
                str,
                nullable=True,
                required=False,
                metadata={
                    "df-eval": {
                        "lookup": {
                            "resolver": "density_class",
                            "key": "density",
                            "on_missing": "default",
                        }
                    }
                },
            ),
        },
        strict=False,
    )
    resolver = DictResolver({2.5: "Medium"}, default="Unknown")

    def initialize_engine(engine):
        engine.register_resolver("density_class", resolver)
        return engine

    pbm = ParquetBlockModel.from_dataframe(
        df[["density"]],
        filename=tmp_path / "report_lookup.parquet",
        schema=schema,
        engine_initializer=initialize_engine,
    )
    _patch_profile(monkeypatch)
    report = pbm.create_report(include_calculated=True, write_html=False)

    assert "density_name" in report.columns
    assert set(ReadingProfileReport.observed_data["density_name"]) == {"Medium"}


def test_temporary_parquet_drives_batch_resolution_and_report_survives_cleanup(
    tmp_path, monkeypatch
):
    pbm = _calculated_model(tmp_path)
    _patch_profile(monkeypatch)
    batch_inputs = {}
    temporary_directories = []
    real_temporary_directory = blockmodel_module.tempfile.TemporaryDirectory

    class TrackedTemporaryDirectory:
        def __init__(self):
            self._temporary_directory = real_temporary_directory()
            self.path = Path(self._temporary_directory.name)
            temporary_directories.append(self.path)

        def __enter__(self):
            return self._temporary_directory.__enter__()

        def __exit__(self, *args):
            return self._temporary_directory.__exit__(*args)

    monkeypatch.setattr(
        blockmodel_module.tempfile, "TemporaryDirectory", TrackedTemporaryDirectory
    )

    def resolve_batches(parquet_file, columns, columns_per_batch, memory_budget):
        batch_inputs["columns"] = list(columns)
        batch_inputs["file_columns"] = parquet_file.schema_arrow.names
        return 2, None

    monkeypatch.setattr(
        blockmodel_module, "resolve_report_columns_per_batch", resolve_batches
    )
    report = pbm.create_report(
        include_calculated=True,
        columns_per_batch=2,
        write_html=False,
    )

    assert report.columns_per_batch == 2
    temporary_path = temporary_directories[0] / "report.parquet"
    assert ReadingProfileReport.observed_path == temporary_path
    assert ReadingProfileReport.observed_path != pbm.blockmodel_path
    assert batch_inputs["columns"] == report.columns
    assert "contained_metal" in batch_inputs["file_columns"]
    assert not temporary_path.exists()
    assert report.to_html() == ReadingProfileReport.HTML
    output = report.save(tmp_path / "saved_after_cleanup.html")
    assert output.read_text(encoding="utf-8") == ReadingProfileReport.HTML


def test_memory_budget_resolves_using_calculated_parquet(tmp_path, monkeypatch):
    pbm = _calculated_model(tmp_path)
    _patch_profile(monkeypatch)

    report = pbm.create_report(
        columns=["tonnes", "contained_metal"],
        include_calculated=True,
        memory_budget="1GiB",
        write_html=False,
    )

    assert report.columns_per_batch is None
    assert report.memory_budget_bytes == 1024 ** 3
    assert not ReadingProfileReport.observed_path.exists()


def test_calculated_report_supports_unbatched_saved_rendering(tmp_path, monkeypatch):
    pbm = _calculated_model(tmp_path)
    _patch_profile(monkeypatch)

    report = pbm.create_report(
        include_calculated=True,
        columns_per_batch=None,
        write_html=True,
        show_progress=False,
    )

    assert report.columns_per_batch is None
    assert report.output_path.exists()
    assert report.output_path.read_text(encoding="utf-8") == ReadingProfileReport.HTML


@pytest.mark.parametrize("batch_size", [None, 1])
def test_real_profiler_renders_materialized_intrinsic_volume(tmp_path, batch_size):
    pytest.importorskip("data_profiling", reason="profiling extra not installed")
    pbm = _plain_model(tmp_path, name="real_profile")

    report = pbm.create_report(
        columns=["volume"],
        include_calculated=True,
        columns_per_batch=batch_size,
        report_path=tmp_path / "real_profile.html",
        show_progress=False,
        write_html=False,
    )

    assert "(𝑓𝑥)" in report.to_html()
    saved_path = report.save()
    assert saved_path.exists()
    assert "(𝑓𝑥)" in saved_path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "failure_point", ["materialization", "batch_resolution", "profiling", "saving"]
)
def test_temporary_parquet_is_removed_when_report_creation_raises(
    tmp_path, monkeypatch, failure_point
):
    pbm = _calculated_model(tmp_path)
    _patch_profile(monkeypatch)
    temporary_paths = []
    real_temporary_directory = blockmodel_module.tempfile.TemporaryDirectory

    class TrackedTemporaryDirectory:
        def __init__(self):
            self._temporary_directory = real_temporary_directory()
            self.path = Path(self._temporary_directory.name)
            temporary_paths.append(self.path / "report.parquet")

        def __enter__(self):
            return self._temporary_directory.__enter__()

        def __exit__(self, *args):
            return self._temporary_directory.__exit__(*args)

    monkeypatch.setattr(
        blockmodel_module.tempfile, "TemporaryDirectory", TrackedTemporaryDirectory
    )

    if failure_point == "materialization":
        def fail_read(*args, **kwargs):
            raise RuntimeError("materialization failed")

        monkeypatch.setattr(pbm, "read", fail_read)
    elif failure_point == "batch_resolution":
        def fail_batch_resolution(parquet_file, **kwargs):
            raise RuntimeError("batch resolution failed")

        monkeypatch.setattr(
            blockmodel_module,
            "resolve_report_columns_per_batch",
            fail_batch_resolution,
        )
    elif failure_point == "profiling":
        class FailingProfileReport(ReadingProfileReport):
            def profile(self):
                type(self).observed_path = self.parquet_path
                assert self.parquet_path.exists()
                raise RuntimeError("profiling failed")

        _patch_profile(monkeypatch, FailingProfileReport)
    else:
        class FailingSaveReport(ReadingProfileReport):
            def save_html(self, output_html):
                raise RuntimeError("saving failed")

        _patch_profile(monkeypatch, FailingSaveReport)

    with pytest.raises(RuntimeError, match="failed"):
        pbm.create_report(include_calculated=True, write_html=failure_point == "saving")

    assert temporary_paths
    assert all(not path.exists() for path in temporary_paths)


def test_old_positional_arguments_keep_their_meaning(tmp_path, monkeypatch):
    pbm = _calculated_model(tmp_path)
    _patch_profile(monkeypatch)
    output = tmp_path / "positional_report.html"

    report = pbm.create_report(
        ["grade"],
        None,
        False,
        False,
        output,
        False,
        None,
    )

    assert report.columns == ["grade"]
    assert report.columns_per_batch is None
    assert report.output_path == output
    assert not output.exists()
    assert ReadingProfileReport.observed_path == pbm.blockmodel_path
