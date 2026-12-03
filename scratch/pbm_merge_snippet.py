"""
Snippet for ParquetBlockModel.merge() — ONE-449 / pbm-spatial-merge

INSERTION POINT: paste both methods into the ParquetBlockModel class body,
immediately before the `rename()` method.

The snippet adds:
  - _assert_grids_conformant()  — static method
  - merge()                     — classmethod
"""

    @staticmethod
    def _assert_grids_conformant(
        left: "ParquetBlockModel",
        right: "ParquetBlockModel",
        tol: float = 1e-6,
    ) -> None:
        """Raise ValueError if the two models cannot be spatially merged.

        Conformance requires:
        - identical block size
        - identical axis orientation
        - corner offset that is an integer multiple of block size on every axis
          (i.e. both grids share the same world-space lattice)
        """
        lg = left.geometry
        rg = right.geometry

        if not np.allclose(lg.local.block_size, rg.local.block_size, atol=tol):
            raise ValueError(
                f"Block size mismatch: left={lg.local.block_size}, right={rg.local.block_size}"
            )

        for axis, lv, rv in [
            ("axis_u", lg.world.axis_u, rg.world.axis_u),
            ("axis_v", lg.world.axis_v, rg.world.axis_v),
            ("axis_w", lg.world.axis_w, rg.world.axis_w),
        ]:
            if not np.allclose(lv, rv, atol=tol):
                raise ValueError(
                    f"Axis orientation mismatch on {axis}: left={lv}, right={rv}"
                )

        delta = np.array(lg.local.corner) - np.array(rg.local.corner)
        fracs = delta / np.array(lg.local.block_size)
        if not np.allclose(fracs, np.round(fracs), atol=tol):
            raise ValueError(
                f"Grid corner misalignment: corners are not on the same lattice. "
                f"left.corner={lg.local.corner}, right.corner={rg.local.corner}, "
                f"block_size={lg.local.block_size}, fractional offset={fracs}"
            )

    @classmethod
    def merge(
        cls,
        left: "ParquetBlockModel",
        right: "ParquetBlockModel",
        output_path: Path,
        how: typing.Literal["left", "outer"] = "left",
        schema: Optional[Union[Path, "DataFrameSchema"]] = None,
        compression: typing.Any = "fast",
        streaming: bool = False,
        batch_size: int = 1_000_000,
    ) -> "ParquetBlockModel":
        """Spatial join of two block models on ``world_id``.

        Joins attribute columns from ``right`` onto ``left`` using ``world_id``
        as the join key, producing a new ``.pbm`` whose geometry spans the
        union of both inputs (``how="outer"``) or only ``left`` (``how="left"``).

        Parameters
        ----------
        left, right : ParquetBlockModel
            Source models. Both must share the same CRS and grid lattice
            (same block size, axis orientation, and corner alignment).
        output_path : Path
            Destination ``.pbm`` file.
        how : {"left", "outer"}, default "left"
            Join type. ``"left"`` keeps all blocks from ``left``; ``"outer"``
            takes the union of both spatial extents.
        schema : DataFrameSchema or Path, optional
            Schema for the output model. When ``None`` a merged schema is
            constructed from both inputs with nullability reconciled against
            actual null presence in the output.
        compression : str or int, default "fast"
            Compression policy forwarded to the output writer.
        streaming : bool, default False
            Opt-in OOM-safe path. Only meaningful when ``how="left"``.

            When ``True`` and ``how="left"``: right attributes are loaded
            fully into memory (positional columns excluded), then ``left``
            is streamed through in ``batch_size`` row batches with a
            ``pd.merge`` per batch. Use this when ``left`` is too large to
            fit in memory alongside ``right``'s attribute columns.

            When ``True`` and ``how="outer"``: ``left`` is still loaded
            fully into memory before merging, so there is no memory saving
            over the non-streaming path. Outer joins require reconstructing
            positional columns for right-only rows from the union geometry,
            which cannot be done incrementally without a sort-merge approach.

            When ``False``: both models are read in one pass and joined via
            a single ``pd.merge`` (faster for small/medium models).

            .. note::
                Row-group sizes of ``left`` and ``right`` need not match.
                The join is always on ``world_id`` values.
        batch_size : int, default 1_000_000
            Batch size used when ``streaming=True`` and ``how="left"``.

        Returns
        -------
        ParquetBlockModel
            The merged block model.

        Raises
        ------
        ValueError
            If the two models have different CRS, incompatible grid geometry
            (block size, axis orientation, or corner misalignment), or
            ``how`` is not recognised.
        """
        if how not in {"left", "outer"}:
            raise ValueError(f"how must be 'left' or 'outer', got {how!r}")

        # CRS guard — both None is fine (local CRS), mismatched is not.
        if left.crs_key != right.crs_key:
            raise ValueError(
                f"Cannot merge block models with different CRS: "
                f"left={left.crs_key}, right={right.crs_key}"
            )

        # Grid conformance guard — fail early before any I/O.
        cls._assert_grids_conformant(left, right)

        _STRUCT = cls.POSITION_COLUMNS
        right_attrs = [c for c in right.columns if c not in _STRUCT]

        # Ensure world_id is present on both sides.
        left.ensure_world_id()
        right.ensure_world_id()

        # ------------------------------------------------------------------
        # Determine output geometry
        # ------------------------------------------------------------------
        if how == "left":
            out_geometry = left.geometry
        else:
            # outer: union of xyz centroids → infer new geometry.
            # Because grids are conformant the inferred geometry will share
            # the same block_size and lattice as both inputs.
            left_xyz = pq.read_table(left.blockmodel_path, columns=["x", "y", "z"]).to_pandas()
            right_xyz = pq.read_table(right.blockmodel_path, columns=["x", "y", "z"]).to_pandas()
            union_xyz = pd.concat([left_xyz, right_xyz], ignore_index=True).drop_duplicates()
            del left_xyz, right_xyz
            out_geometry = RegularGeometry.from_multi_index(
                pd.MultiIndex.from_frame(union_xyz[["x", "y", "z"]])
            )
            del union_xyz

        compression_policy = schema_utils.resolve_active_compression_policy(compression)
        loaded_schema = cls._load_schema(schema) if schema is not None else None

        # ------------------------------------------------------------------
        # Join: right attributes onto left via world_id
        # ------------------------------------------------------------------
        right_read_cols = ["world_id"] + right_attrs

        if streaming:
            # streaming left: right attrs fit in memory; left streams in batches.
            # streaming outer: no memory saving — left is loaded fully anyway
            # because right-only row reconstruction requires the union geometry
            # which cannot be determined incrementally.
            rdf_full = pq.read_table(right.blockmodel_path, columns=right_read_cols).to_pandas()

            with atomic_output_file(output_path) as tmp_path:
                writer: Optional[pq.ParquetWriter] = None
                try:
                    if how == "left":
                        for batch in left._iter_batches(list(left.columns), batch_size=batch_size):
                            ldf = pa.Table.from_batches([batch]).to_pandas(ignore_metadata=True)
                            merged = ldf.merge(rdf_full, on="world_id", how="left")
                            table = pa.Table.from_pandas(merged, preserve_index=False)
                            meta = cls._build_schema_metadata(
                                geometry=out_geometry,
                                schema=loaded_schema,
                                base_metadata=dict(table.schema.metadata or {}),
                                compression=compression_policy,
                            )
                            table = table.replace_schema_metadata(meta)
                            if writer is None:
                                writer = pq.ParquetWriter(
                                    tmp_path,
                                    table.schema,
                                    **schema_utils.build_parquet_compression_kwargs(
                                        table.column_names, compression_policy
                                    ),
                                )
                            else:
                                table = table.cast(writer.schema)
                            writer.write_table(table)
                    else:
                        # outer: no streaming benefit — left must be fully loaded.
                        ldf_full = pq.read_table(left.blockmodel_path).to_pandas()
                        merged = ldf_full.merge(rdf_full, on="world_id", how="outer")
                        del ldf_full
                        table = pa.Table.from_pandas(merged, preserve_index=False)
                        meta = cls._build_schema_metadata(
                            geometry=out_geometry,
                            schema=loaded_schema,
                            base_metadata=dict(table.schema.metadata or {}),
                            compression=compression_policy,
                        )
                        table = table.replace_schema_metadata(meta)
                        writer = pq.ParquetWriter(
                            tmp_path,
                            table.schema,
                            **schema_utils.build_parquet_compression_kwargs(
                                table.column_names, compression_policy
                            ),
                        )
                        writer.write_table(table)
                finally:
                    if writer is not None:
                        writer.close()
            del rdf_full

        else:
            # Non-streaming: read both sides fully, single pd.merge.
            ldf = pq.read_table(left.blockmodel_path).to_pandas()
            rdf = pq.read_table(right.blockmodel_path, columns=right_read_cols).to_pandas()
            merged = ldf.merge(rdf, on="world_id", how=how)
            del ldf, rdf

            # For outer joins, right-only rows lack left positional columns;
            # reconstruct them from world_id via the output geometry.
            if how == "outer":
                right_only = merged["block_id"].isna()
                if right_only.any():
                    wids = merged.loc[right_only, "world_id"].to_numpy(dtype=np.int64)
                    offset, scale, bits_per_axis = get_world_id_encoding_params(
                        right.geometry.world_id_encoding
                    )
                    rx, ry, rz = decode_world_coordinates(
                        wids, offset=offset, scale=scale, bits_per_axis=bits_per_axis
                    )
                    bids = out_geometry.row_index_from_xyz(rx, ry, rz)
                    ri, rj, rk = out_geometry.ijk_from_row_index(bids)
                    merged.loc[right_only, "block_id"] = bids.astype(np.int32)
                    merged.loc[right_only, "i"] = ri.astype(np.int32)
                    merged.loc[right_only, "j"] = rj.astype(np.int32)
                    merged.loc[right_only, "k"] = rk.astype(np.int32)
                    merged.loc[right_only, "x"] = rx.astype(np.float32)
                    merged.loc[right_only, "y"] = ry.astype(np.float32)
                    merged.loc[right_only, "z"] = rz.astype(np.float32)

            table = pa.Table.from_pandas(merged, preserve_index=False)
            del merged
            meta = cls._build_schema_metadata(
                geometry=out_geometry,
                schema=loaded_schema,
                base_metadata=dict(table.schema.metadata or {}),
                compression=compression_policy,
            )
            table = table.replace_schema_metadata(meta)
            pq.write_table(
                table,
                output_path,
                **schema_utils.build_parquet_compression_kwargs(
                    table.column_names, compression_policy
                ),
            )

        # ------------------------------------------------------------------
        # Schema nullability reconciliation
        # ------------------------------------------------------------------
        # When no schema was passed explicitly, attempt to build a merged
        # schema from whichever of left/right carry an embedded schema in
        # their parquet metadata (populated via load_embedded_schema during
        # __init__).  Column specs are deep-copied from both input schemas
        # (left takes precedence for overlapping names) and nullable=True is
        # forced on any column that actually contains nulls in the output
        # (which arises naturally from outer joins or left joins where right
        # has no matching world_id).  Failure is non-fatal: a warning is
        # emitted and the output is written without an embedded schema.
        if loaded_schema is None:
            left_schema = left.schema
            right_schema = right.schema
            if left_schema is not None or right_schema is not None:
                try:
                    import copy
                    sample = pq.read_table(output_path).to_pandas()
                    merged_columns: dict = {}
                    for src_schema in (left_schema, right_schema):
                        if src_schema is None:
                            continue
                        for col_name, col_spec in (getattr(src_schema, "columns", {}) or {}).items():
                            if col_name in merged_columns:
                                continue
                            col_copy = copy.deepcopy(col_spec)
                            if col_name in sample.columns and sample[col_name].isna().any():
                                try:
                                    object.__setattr__(col_copy, "nullable", True)
                                except (AttributeError, TypeError):
                                    try:
                                        col_copy.nullable = True
                                    except AttributeError:
                                        pass
                            merged_columns[col_name] = col_copy
                    if merged_columns:
                        base = left_schema if left_schema is not None else right_schema
                        loaded_schema = copy.deepcopy(base)
                        loaded_schema.columns = merged_columns
                        table = pq.read_table(output_path)
                        meta = cls._build_schema_metadata(
                            geometry=out_geometry,
                            schema=loaded_schema,
                            base_metadata=dict(table.schema.metadata or {}),
                            compression=compression_policy,
                        )
                        table = table.replace_schema_metadata(meta)
                        pq.write_table(
                            table,
                            output_path,
                            **schema_utils.build_parquet_compression_kwargs(
                                table.column_names, compression_policy
                            ),
                        )
                except Exception as exc:
                    logger.warning("Schema nullability reconciliation skipped: %s", exc)

        return cls(
            blockmodel_path=output_path,
            geometry=out_geometry,
            schema=loaded_schema,
        )
