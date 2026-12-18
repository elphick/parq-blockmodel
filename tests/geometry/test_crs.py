import pytest

from parq_blockmodel.crs import CRSDef
from parq_blockmodel.geometry import RegularGeometry


def test_crs_from_string_and_equality():
    a = CRSDef.from_string("EPSG:4326")
    b = CRSDef("EPSG", 4326)
    assert a == b
    assert hash(a) == hash(b)
    assert a.to_string() == "EPSG:4326"


def test_local_crs_and_metadata_roundtrip():
    c = CRSDef("LOCAL", "site-123", name="Local site")
    meta = c.to_metadata()
    assert meta["authority"] == "LOCAL"
    assert meta["code"] == "site-123"
    d = CRSDef.from_metadata(meta)
    assert d == c
    assert d.name == c.name


def test_wkt_not_in_equality():
    c1 = CRSDef("EPSG", 3857, name="Web", wkt="WKT1")
    c2 = CRSDef("EPSG", 3857, name="Web Changed", wkt=None)
    assert c1 == c2


def test_geometry_metadata_compatibility_with_srs_string():
    geom = RegularGeometry.create(crs="EPSG:32754")
    m = geom.to_metadata_dict()
    # New structured crs may be present; legacy srs string must be present
    assert "srs" in m
    # Simulate storing and loading via parquet metadata roundtrip
    loaded = RegularGeometry.from_metadata(m)
    assert loaded.crs_string == geom.crs_string
    assert loaded.world.crs == geom.world.crs


def test_geometry_serializes_structured_crs():
    geom = RegularGeometry.create(crs="EPSG:4326")
    m = geom.to_metadata_dict()
    assert "crs" in m
    # roundtrip
    geom2 = RegularGeometry.from_metadata(m)
    assert geom2.world.crs == geom.world.crs


def test_srs_accessors_are_deprecated():
    geom = RegularGeometry.create(crs=CRSDef("EPSG", 28350))

    with pytest.warns(DeprecationWarning, match=r"RegularGeometry\.srs"):
        assert geom.srs == "EPSG:28350"
    with pytest.warns(DeprecationWarning, match=r"WorldFrame\.srs"):
        assert geom.world.srs == "EPSG:28350"


def test_legacy_srs_only_metadata_warns():
    geom = RegularGeometry.create(crs="EPSG:28350")
    metadata = geom.to_metadata_dict()
    del metadata["crs"]

    with pytest.warns(DeprecationWarning, match="structured 'crs' field"):
        loaded = RegularGeometry.from_metadata(metadata)

    assert loaded.crs == CRSDef("EPSG", 28350)
