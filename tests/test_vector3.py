
"""Unit tests for three-dimensional vector mathematics."""

import math

import pytest

from ade.core import Vector3


def test_default_vector():
    assert Vector3() == Vector3(0, 0, 0)


def test_addition():
    assert Vector3(1, 2, 3) + Vector3(4, 5, 6) == Vector3(5, 7, 9)


def test_subtraction():
    assert Vector3(5, 7, 9) - Vector3(1, 2, 3) == Vector3(4, 5, 6)


def test_scalar_multiplication():
    assert Vector3(1, 2, 3) * 2 == Vector3(2, 4, 6)


def test_reverse_multiplication():
    assert 2 * Vector3(1, 2, 3) == Vector3(2, 4, 6)


def test_scalar_division():
    assert Vector3(2, 4, 6) / 2 == Vector3(1, 2, 3)


def test_division_by_zero():
    with pytest.raises(ZeroDivisionError):
        Vector3(1, 2, 3) / 0


def test_negation():
    assert -Vector3(1, 2, 3) == Vector3(-1, -2, -3)


def test_magnitude_squared():
    assert Vector3(3, 4, 12).magnitude_squared() == 169


def test_magnitude():
    assert Vector3(3, 4, 12).magnitude() == pytest.approx(13)


def test_normalization():
    vector = Vector3(3, 4, 12).normalized()

    assert vector.x == pytest.approx(3 / 13)
    assert vector.y == pytest.approx(4 / 13)
    assert vector.z == pytest.approx(12 / 13)
    assert vector.magnitude() == pytest.approx(1)


def test_zero_vector_normalization():
    with pytest.raises(ValueError):
        Vector3().normalized()


def test_dot_product():
    a = Vector3(1, 2, 3)
    b = Vector3(4, 5, 6)

    assert a.dot(b) == 32


def test_orthogonal_dot_product():
    assert Vector3(1, 0, 0).dot(Vector3(0, 1, 0)) == 0


def test_cross_product():
    a = Vector3(1, 0, 0)
    b = Vector3(0, 1, 0)

    assert a.cross(b) == Vector3(0, 0, 1)


def test_cross_product_anticommutativity():
    a = Vector3(1, 2, 3)
    b = Vector3(4, 5, 6)

    assert a.cross(b) == -b.cross(a)


def test_cross_product_orthogonality():
    a = Vector3(1, 2, 3)
    b = Vector3(4, 5, 6)

    result = a.cross(b)

    assert result.dot(a) == pytest.approx(0)
    assert result.dot(b) == pytest.approx(0)


def test_parallel_cross_product():
    a = Vector3(1, 2, 3)
    b = Vector3(2, 4, 6)

    assert a.cross(b) == Vector3()


def test_distance():
    a = Vector3(0, 0, 0)
    b = Vector3(3, 4, 12)

    assert a.distance_to(b) == pytest.approx(13)


def test_right_angle():
    a = Vector3(1, 0, 0)
    b = Vector3(0, 1, 0)

    assert a.angle_to(b) == pytest.approx(math.pi / 2)


def test_parallel_angle():
    a = Vector3(1, 2, 3)
    b = Vector3(2, 4, 6)

    assert a.angle_to(b) == pytest.approx(0)


def test_opposite_angle():
    a = Vector3(1, 0, 0)
    b = Vector3(-1, 0, 0)

    assert a.angle_to(b) == pytest.approx(math.pi)


def test_zero_vector_angle():
    with pytest.raises(ValueError):
        Vector3().angle_to(Vector3(1, 0, 0))

    with pytest.raises(ValueError):
        Vector3(1, 0, 0).angle_to(Vector3())


def test_to_tuple():
    assert Vector3(1, 2, 3).to_tuple() == (1, 2, 3)
