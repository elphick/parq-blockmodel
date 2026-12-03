"""Tests for ParquetBlockModel.merge() — ONE-449 / pbm-spatial-merge."""
import pytest
import numpy as np
from pathlib import Path

from parq_blockmodel import ParquetBlockModel


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def left_pbm(tmp_path):
    """3×3×3 model, corner at (0,0,0), block_size (1,1,1). 27 blocks."""
    return ParquetBlockModel.create_toy_blockmodel(
        tmp_path / "left.pbm",
        shape=(3, 3, 3),
        block_size=(1, 1, 1),
        corner=(0.5, 0.5, 0.5),
        grade_name="grade_left",
    )


@pytest.fixture()
def right_pbm(tmp_path):
    """4×4×4 model on the same lattice, corner offset by 1 block. 64 blocks.
    Overlaps left on a 3×3×3 sub-volume (27 shared world_ids).
    """
    return ParquetBlockModel.create_toy_blockmodel(
        tmp_path / "right.pbm",
        shape=(4, 4, 4),
        block_size=(1, 1, 1),
        corner=(0.5, 0.5, 0.5),
        grade_name="grade_right",
    )


@pytest.fixture()
def right_offset_pbm(tmp_path):
    """3×3×3 model offset by 3 blocks — no overlap with left_pbm."""
    return ParquetBlockModel.create_toy_blockmodel(
        tmp_path / "right_offset.pbm",
        shape=(3, 3, 3),
        block_size=(1, 1, 1),
        corner=(3.5, 3.5, 3.5),
        grade_name="grade_right",
    )


# ---------------------------------------------------------------------------
# _assert_grids_conformant
# ---------------------------------------------------------------------------

class TestAssertGridsConformant:
    def test_passes_for_same_lattice(self, left_pbm, right_pbm):
        ParquetBlockModel._assert_grids_conformant(left_pbm, right_pbm)

    def test_passes_for_offset_lattice(self, left_pbm, right_offset_pbm):
        ParquetBlockModel._assert_grids_conformant(left_pbm, right_offset_pbm)

    def test_raises_on_block_size_mismatch(self, tmp_path, left_pbm):
        different_size = ParquetBlockModel.create_toy_blockmodel(
            tmp_path / "big.pbm",
            shape=(3, 3, 3),
            block_size=(2, 2, 2),
            corner=(0.5, 0.5, 0.5),
        )
        with pytest.raises(ValueError, match="Block size mismatch"):
            ParquetBlockModel._assert_grids_conformant(left_pbm, different_size)

    def test_raises_on_corner_misalignment(self, tmp_path, left_pbm):
        misaligned = ParquetBlockModel.create_toy_blockmodel(
            tmp_path / "misaligned.pbm",
            shape=(3, 3, 3),
            block_size=(1, 1, 1),
            corner=(0.7, 0.5, 0.5),  # 0.2 offset — not integer multiple of block_size
        )
        with pytest.raises(ValueError, match="misalignment"):
            ParquetBlockModel._assert_grids_conformant(left_pbm, misaligned)


# ---------------------------------------------------------------------------
# merge — left join
# ---------------------------------------------------------------------------

class TestMergeLeft:
    def test_row_count(self, tmp_path, left_pbm, right_pbm):
        out = ParquetBlockModel.merge(left_pbm, right_pbm, tmp_path / "out.pbm")
        assert len(out.read(index=None)) == 27

    def test_right_attrs_present(self, tmp_path, left_pbm, right_pbm):
        out = ParquetBlockModel.merge(left_pbm, right_pbm, tmp_path / "out.pbm")
        assert "grade_right" in out.attributes

    def test_left_attrs_present(self, tmp_path, left_pbm, right_pbm):
        out = ParquetBlockModel.merge(left_pbm, right_pbm, tmp_path / "out.pbm")
        assert "grade_left" in out.attributes

    def test_no_positional_duplication(self, tmp_path, left_pbm, right_pbm):
        out = ParquetBlockModel.merge(left_pbm, right_pbm, tmp_path / "out.pbm")
        df = out.read(index=None)
        # Each positional column should appear exactly once
        for col in ["block_id", "world_id", "i", "j", "k", "x", "y", "z"]:
            assert df.columns.tolist().count(col) <= 1

    def test_geometry_unchanged(self, tmp_path, left_pbm, right_pbm):
        out = ParquetBlockModel.merge(left_pbm, right_pbm, tmp_path / "out.pbm")
        assert np.allclose(out.geometry.local.block_size, left_pbm.geometry.local.block_size)
        assert np.allclose(out.geometry.local.corner, left_pbm.geometry.local.corner)

    def test_no_overlap_produces_all_nulls_in_right_col(self, tmp_path, left_pbm, right_offset_pbm):
        out = ParquetBlockModel.merge(left_pbm, right_offset_pbm, tmp_path / "out.pbm")
        df = out.read(index=None)
        assert df["grade_right"].isna().all()


# ---------------------------------------------------------------------------
# merge — outer join
# ---------------------------------------------------------------------------

class TestMergeOuter:
    def test_row_count_is_union(self, tmp_path, left_pbm, right_pbm):
        # left=27, right=64, overlap=27 → union=64
        out = ParquetBlockModel.merge(left_pbm, right_pbm, tmp_path / "out.pbm", how="outer")
        assert len(out.read(index=None)) == 64

    def test_right_only_rows_have_null_left_attrs(self, tmp_path, left_pbm, right_pbm):
        out = ParquetBlockModel.merge(left_pbm, right_pbm, tmp_path / "out.pbm", how="outer")
        df = out.read(index=None)
        # right-only rows (beyond left's 3×3×3 extent) should have null grade_left
        assert df["grade_left"].isna().any()

    def test_positional_columns_fully_populated(self, tmp_path, left_pbm, right_pbm):
        out = ParquetBlockModel.merge(left_pbm, right_pbm, tmp_path / "out.pbm", how="outer")
        df = out.read(index=None)
        for col in ["block_id", "x", "y", "z"]:
            assert not df[col].isna().any(), f"{col} has unexpected nulls"

    def test_no_overlap_outer_row_count(self, tmp_path, left_pbm, right_offset_pbm):
        out = ParquetBlockModel.merge(left_pbm, right_offset_pbm, tmp_path / "out.pbm", how="outer")
        assert len(out.read(index=None)) == 54  # 27 + 27, no overlap


# ---------------------------------------------------------------------------
# merge — streaming left join
# ---------------------------------------------------------------------------

class TestMergeStreaming:
    def test_streaming_left_matches_non_streaming(self, tmp_path, left_pbm, right_pbm):
        out_std = ParquetBlockModel.merge(
            left_pbm, right_pbm, tmp_path / "out_std.pbm"
        )
        out_stream = ParquetBlockModel.merge(
            left_pbm, right_pbm, tmp_path / "out_stream.pbm",
            streaming=True, batch_size=10,
        )
        df_std = out_std.read(index=None).sort_values("world_id").reset_index(drop=True)
        df_stream = out_stream.read(index=None).sort_values("world_id").reset_index(drop=True)
        assert list(df_std.columns) == list(df_stream.columns)
        assert len(df_std) == len(df_stream)
        for col in ["grade_left", "grade_right"]:
            np.testing.assert_allclose(
                df_std[col].fillna(-1).to_numpy(),
                df_stream[col].fillna(-1).to_numpy(),
                rtol=1e-5,
            )

    def test_streaming_small_batch(self, tmp_path, left_pbm, right_pbm):
        """batch_size=1 forces every row through a separate merge call."""
        out = ParquetBlockModel.merge(
            left_pbm, right_pbm, tmp_path / "out.pbm",
            streaming=True, batch_size=1,
        )
        assert len(out.read(index=None)) == 27


# ---------------------------------------------------------------------------
# merge — guard conditions
# ---------------------------------------------------------------------------

class TestMergeGuards:
    def test_invalid_how_raises(self, tmp_path, left_pbm, right_pbm):
        with pytest.raises(ValueError, match="how must be"):
            ParquetBlockModel.merge(left_pbm, right_pbm, tmp_path / "out.pbm", how="inner")

    def test_block_size_mismatch_raises(self, tmp_path, left_pbm):
        different_size = ParquetBlockModel.create_toy_blockmodel(
            tmp_path / "big.pbm",
            shape=(3, 3, 3),
            block_size=(2, 2, 2),
            corner=(0.5, 0.5, 0.5),
        )
        with pytest.raises(ValueError, match="Block size mismatch"):
            ParquetBlockModel.merge(left_pbm, different_size, tmp_path / "out.pbm")

    def test_corner_misalignment_raises(self, tmp_path, left_pbm):
        misaligned = ParquetBlockModel.create_toy_blockmodel(
            tmp_path / "misaligned.pbm",
            shape=(3, 3, 3),
            block_size=(1, 1, 1),
            corner=(0.7, 0.5, 0.5),
        )
        with pytest.raises(ValueError, match="misalignment"):
            ParquetBlockModel.merge(left_pbm, misaligned, tmp_path / "out.pbm")
