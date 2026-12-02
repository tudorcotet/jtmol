"""Forms `parse_angle` accepts and rejects."""

import math

import pytest

from jtmol.utility.angle import parse_angle


def test_accepted_forms():
    assert parse_angle(None) is None
    assert parse_angle(1.5) == 1.5
    assert parse_angle(2) == 2.0 and isinstance(parse_angle(2), float)
    assert parse_angle("1.25") == 1.25
    assert parse_angle("0 rad") == 0.0
    assert parse_angle("180 deg") == math.pi
    assert abs(parse_angle("-90 degrees") + math.pi / 2) < 1e-12
    assert parse_angle("  3.14 radian ") == 3.14


@pytest.mark.parametrize("bad", ["180 gradian", "1 2 3"])
def test_unknown_unit_or_shape_raises(bad):
    with pytest.raises(ValueError):
        parse_angle(bad)


def test_other_types_raise():
    with pytest.raises(TypeError):
        parse_angle([1, 2])
