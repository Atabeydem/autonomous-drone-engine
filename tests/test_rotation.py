
"""Unit tests for ADE rotation mathematics."""

import math

import pytest

from ade.core import (
    Matrix2,
    Matrix3,
    Vector2,
    Vector3,
    rotation_2d,
    rotation_x,
    rotation_y,
    rotation_z,
    is_rotation_matrix,
)


ROTATIONS = [
    rotation_2d,
    rotation_x,
    rotation_y,
    rotation_z,
]


@pytest.mark.parametrize(
    "angle, expected",
    [
        (math.pi / 2, (0, 1)),
        (math.pi, (-1, 0)),
        (-math.pi / 2, (0, -1)),
    ],
)
def test_rotation_2d(angle, expected):
    result = rotation_2d(angle) @ Vector2(1, 0)

    assert result.to_tuple() == pytest.approx(
        expected, abs=1e-10
    )


@pytest.mark.parametrize(
    "rotation, vector, expected",
    [
        (
            rotation_x,
            Vector3(0, 1, 0),
            (0, 0, 1),
        ),
        (
            rotation_y,
            Vector3(0, 0, 1),
            (1, 0, 0),
        ),
        (
            rotation_z,
            Vector3(1, 0, 0),
            (0, 1, 0),
        ),
    ],
)
def test_axis_quarter_turn(
    rotation, vector, expected
):
    result = rotation(math.pi / 2) @ vector

    assert result.to_tuple() == pytest.approx(
        expected, abs=1e-10
    )


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_zero_angle(rotation):
    matrix = rotation(0)

    assert matrix == type(matrix).identity()


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_rotation_properties(rotation):
    matrix = rotation(math.pi / 3)

    assert is_rotation_matrix(matrix)
    assert matrix.determinant() == pytest.approx(1)

    if isinstance(matrix, Matrix2):
        vector = Vector2(3, 4)
    else:
        vector = Vector3(3, 4, 12)

    result = matrix @ vector

    assert result.magnitude() == pytest.approx(
        vector.magnitude()
    )


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_inverse_rotation(rotation):
    angle = math.pi / 5

    matrix = rotation(angle)
    inverse = rotation(-angle)

    for actual, expected in zip(
        inverse.rows,
        matrix.transpose().rows,
    ):
        assert actual == pytest.approx(
            expected, abs=1e-10
        )

    product = matrix @ inverse
    identity = type(matrix).identity()

    for actual, expected in zip(
        product.rows,
        identity.rows,
    ):
        assert actual == pytest.approx(
            expected, abs=1e-10
        )


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_invalid_angle(rotation):
    with pytest.raises(ValueError):
        rotation(float("inf"))


def test_reflection_is_not_rotation():
    reflection = Matrix3((
        (-1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
    ))

    assert not is_rotation_matrix(reflection)


def test_shear_is_not_rotation():
    shear = Matrix2((
        (1, 1),
        (0, 1),
    ))

    assert not is_rotation_matrix(shear)
