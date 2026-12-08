
"""Unit tests for two-dimensional vector mathematics."""

import math

import pytest

from ade.core import Vector2


def test_default_vector():
    assert Vector2() == Vector2(0, 0)


def test_addition():
    assert Vector2(1, 2) + Vector2(3, 4) == Vector2(4, 6)


def test_subtraction():
    assert Vector2(5, 7) - Vector2(2, 3) == Vector2(3, 4)


def test_scalar_multiplication():
    assert Vector2(2, 3) * 2 == Vector2(4, 6)


def test_reverse_multiplication():
    assert 2 * Vector2(2, 3) == Vector2(4, 6)


def test_scalar_division():
    assert Vector2(4, 6) / 2 == Vector2(2, 3)


def test_division_by_zero():
    with pytest.raises(ZeroDivisionError):
        Vector2(4, 6) / 0


def test_negation():
    assert -Vector2(2, 3) == Vector2(-2, -3)


def test_magnitude_squared():
    assert Vector2(3, 4).magnitude_squared() == 25


def test_magnitude():
    assert Vector2(3, 4).magnitude() == pytest.approx(5)


def test_normalization():
    vector = Vector2(3, 4).normalized()

    assert vector.x == pytest.approx(0.6)
    assert vector.y == pytest.approx(0.8)
    assert vector.magnitude() == pytest.approx(1)


def test_zero_vector_normalization():
    with pytest.raises(ValueError):
        Vector2().normalized()


def test_dot_product():
    assert Vector2(1, 2).dot(Vector2(3, 4)) == 11


def test_orthogonal_dot_product():
    assert Vector2(1, 0).dot(Vector2(0, 1)) == 0


def test_cross_product():
    assert Vector2(1, 0).cross(Vector2(0, 1)) == 1


def test_distance():
    assert Vector2(1, 2).distance_to(
        Vector2(4, 6)
    ) == pytest.approx(5)


def test_angle():
    assert Vector2(0, 1).angle() == pytest.approx(
        math.pi / 2
    )


def test_zero_vector_angle():
    with pytest.raises(ValueError):
        Vector2().angle()


def test_rotation():
    vector = Vector2(1, 0).rotated(math.pi / 2)

    assert vector.x == pytest.approx(0)
    assert vector.y == pytest.approx(1)


def test_to_tuple():
    assert Vector2(3, 4).to_tuple() == (3, 4)
