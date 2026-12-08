
"""Unit tests for ADE Euler angle mathematics."""

import math

import pytest

from ade.core import (
    EulerAngles,
    Matrix3,
    Vector3,
    rotation_x,
    rotation_y,
    rotation_z,
    is_rotation_matrix,
)


def assert_matrix_close(actual, expected):
    for actual_row, expected_row in zip(
        actual.rows,
        expected.rows,
    ):
        assert actual_row == pytest.approx(
            expected_row,
            abs=1e-10,
        )


def test_default_orientation():
    angles = EulerAngles()

    assert angles.to_tuple() == (0, 0, 0)
    assert angles.to_matrix() == Matrix3.identity()
    assert not angles.is_gimbal_locked()


@pytest.mark.parametrize(
    "angles, expected",
    [
        (
            EulerAngles(roll=math.pi / 2),
            rotation_x(math.pi / 2),
        ),
        (
            EulerAngles(pitch=math.pi / 2),
            rotation_y(math.pi / 2),
        ),
        (
            EulerAngles(yaw=math.pi / 2),
            rotation_z(math.pi / 2),
        ),
    ],
)
def test_single_axis_rotation(angles, expected):
    assert_matrix_close(
        angles.to_matrix(),
        expected,
    )


def test_rotation_order():
    angles = EulerAngles.from_degrees(
        roll=90,
        pitch=0,
        yaw=90,
    )

    vector = Vector3(1, 0, 0)
    result = angles.to_matrix() @ vector

    assert result.to_tuple() == pytest.approx(
        (0, 1, 0),
        abs=1e-10,
    )

    reverse = (
        rotation_x(math.pi / 2)
        @ rotation_z(math.pi / 2)
        @ vector
    )

    assert reverse.to_tuple() == pytest.approx(
        (0, 0, 1),
        abs=1e-10,
    )


@pytest.mark.parametrize(
    "degrees",
    [
        (15, 30, 60),
        (-45, 20, 90),
        (120, -60, -135),
    ],
)
def test_rotation_properties(degrees):
    angles = EulerAngles.from_degrees(*degrees)
    matrix = angles.to_matrix()

    assert is_rotation_matrix(matrix)
    assert matrix.determinant() == pytest.approx(1)
    assert angles.to_degrees() == pytest.approx(degrees)

    vector = Vector3(3, 4, 12)
    rotated = matrix @ vector

    assert rotated.magnitude() == pytest.approx(
        vector.magnitude()
    )


@pytest.mark.parametrize(
    "degrees",
    [
        (0, 0, 0),
        (15, 30, 60),
        (-45, -20, 90),
        (120, 60, -135),
    ],
)
def test_matrix_roundtrip(degrees):
    original = EulerAngles.from_degrees(*degrees)

    matrix = original.to_matrix()
    recovered = EulerAngles.from_matrix(matrix)

    assert recovered.to_tuple() == pytest.approx(
        original.to_tuple(),
        abs=1e-10,
    )

    assert_matrix_close(
        recovered.to_matrix(),
        matrix,
    )


@pytest.mark.parametrize("pitch", [90, -90])
def test_gimbal_lock(pitch):
    original = EulerAngles.from_degrees(
        roll=25,
        pitch=pitch,
        yaw=70,
    )

    assert original.is_gimbal_locked()

    matrix = original.to_matrix()
    recovered = EulerAngles.from_matrix(matrix)

    assert recovered.is_gimbal_locked()
    assert recovered.roll == pytest.approx(0)

    assert_matrix_close(
        recovered.to_matrix(),
        matrix,
    )


@pytest.mark.parametrize(
    "pitch",
    [
        math.pi / 2 - 1e-7,
        -math.pi / 2 + 1e-7,
    ],
)
def test_near_gimbal_lock(pitch):
    original = EulerAngles(
        roll=0.4,
        pitch=pitch,
        yaw=0.8,
    )

    assert not original.is_gimbal_locked()

    recovered = EulerAngles.from_matrix(
        original.to_matrix()
    )

    assert_matrix_close(
        recovered.to_matrix(),
        original.to_matrix(),
    )


@pytest.mark.parametrize(
    "values",
    [
        (float("inf"), 0, 0),
        (0, float("nan"), 0),
        (0, 0, float("-inf")),
    ],
)
def test_invalid_angles(values):
    with pytest.raises(ValueError):
        EulerAngles(*values)


@pytest.mark.parametrize(
    "matrix",
    [
        Matrix3((
            (-1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
        )),
        Matrix3((
            (1, 1, 0),
            (0, 1, 0),
            (0, 0, 1),
        )),
    ],
)
def test_invalid_rotation_matrix(matrix):
    with pytest.raises(ValueError):
        EulerAngles.from_matrix(matrix)
