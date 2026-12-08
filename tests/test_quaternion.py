
"""Unit tests for ADE quaternion mathematics."""

import math

import pytest

from ade.core import (
    Quaternion,
    Vector3,
    Matrix3,
    EulerAngles,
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


def assert_same_orientation(a, b):
    dot = a.normalized().dot(b.normalized())

    assert abs(dot) == pytest.approx(1, abs=1e-10)


def test_identity():
    q = Quaternion.identity()

    assert q.to_tuple() == (1, 0, 0, 0)
    assert q.to_matrix() == Matrix3.identity()
    assert q.rotate(Vector3(1, 2, 3)) == Vector3(1, 2, 3)


def test_hamilton_product():
    i = Quaternion(0, 1, 0, 0)
    j = Quaternion(0, 0, 1, 0)
    k = Quaternion(0, 0, 0, 1)

    assert i * j == k
    assert j * i == -k


def test_normalization():
    q = Quaternion(1, 2, 3, 4)

    assert q.magnitude_squared() == 30
    assert q.magnitude() == pytest.approx(math.sqrt(30))
    assert q.normalized().magnitude() == pytest.approx(1)


def test_inverse():
    q = Quaternion(1, 2, 3, 4)

    assert q.conjugate() == Quaternion(1, -2, -3, -4)

    for result in (q * q.inverse(), q.inverse() * q):
        assert result.to_tuple() == pytest.approx(
            (1, 0, 0, 0),
            abs=1e-10,
        )


def test_zero_quaternion():
    q = Quaternion(0, 0, 0, 0)

    with pytest.raises(ValueError):
        q.normalized()

    with pytest.raises(ValueError):
        q.inverse()

    with pytest.raises(ValueError):
        q.to_matrix()


@pytest.mark.parametrize(
    "axis, vector, expected",
    [
        (
            Vector3(1, 0, 0),
            Vector3(0, 1, 0),
            (0, 0, 1),
        ),
        (
            Vector3(0, 1, 0),
            Vector3(0, 0, 1),
            (1, 0, 0),
        ),
        (
            Vector3(0, 0, 1),
            Vector3(1, 0, 0),
            (0, 1, 0),
        ),
    ],
)
def test_axis_angle_rotation(axis, vector, expected):
    q = Quaternion.from_axis_angle(axis, math.pi / 2)

    assert q.rotate(vector).to_tuple() == pytest.approx(
        expected,
        abs=1e-10,
    )

    assert q.rotate(vector).magnitude() == pytest.approx(
        vector.magnitude()
    )


@pytest.mark.parametrize(
    "degrees",
    [
        (0, 0, 0),
        (15, 30, 60),
        (-45, -20, 90),
        (25, 90, 70),
    ],
)
def test_euler_roundtrip(degrees):
    original = EulerAngles.from_degrees(*degrees)
    q = Quaternion.from_euler(original)

    assert q.magnitude() == pytest.approx(1)
    assert is_rotation_matrix(q.to_matrix())

    assert_matrix_close(
        q.to_matrix(),
        original.to_matrix(),
    )

    recovered = q.to_euler()

    assert_matrix_close(
        recovered.to_matrix(),
        original.to_matrix(),
    )


@pytest.mark.parametrize(
    "matrix",
    [
        Matrix3.identity(),
        rotation_x(math.pi),
        rotation_y(math.pi),
        rotation_z(math.pi),
    ],
)
def test_matrix_roundtrip(matrix):
    q = Quaternion.from_matrix(matrix)

    assert q.magnitude() == pytest.approx(1)
    assert_matrix_close(q.to_matrix(), matrix)


def test_rotation_composition():
    qx = Quaternion.from_axis_angle(
        Vector3(1, 0, 0),
        math.pi / 2,
    )

    qz = Quaternion.from_axis_angle(
        Vector3(0, 0, 1),
        math.pi / 2,
    )

    combined = qz * qx

    assert_matrix_close(
        combined.to_matrix(),
        rotation_z(math.pi / 2) @ rotation_x(math.pi / 2),
    )


def test_sign_equivalence():
    q = Quaternion.from_euler(
        EulerAngles.from_degrees(15, 30, 60)
    )

    assert_same_orientation(q, -q)
    assert_matrix_close(q.to_matrix(), (-q).to_matrix())


def test_slerp_midpoint():
    start = Quaternion.identity()

    target = Quaternion.from_axis_angle(
        Vector3(0, 0, 1),
        math.radians(120),
    )

    middle = start.slerp(target, 0.5)

    assert middle.magnitude() == pytest.approx(1)

    assert middle.rotate(
        Vector3(1, 0, 0)
    ).to_tuple() == pytest.approx(
        (0.5, math.sqrt(3) / 2, 0),
        abs=1e-10,
    )


def test_slerp_endpoints():
    start = Quaternion.identity()
    target = Quaternion.from_euler(
        EulerAngles.from_degrees(30, 45, 60)
    )

    assert_same_orientation(
        start.slerp(target, 0),
        start,
    )

    assert_same_orientation(
        start.slerp(target, 1),
        target,
    )


def test_slerp_antipodal():
    q = Quaternion.from_euler(
        EulerAngles.from_degrees(30, 45, 60)
    )

    middle = q.slerp(-q, 0.5)

    assert_same_orientation(middle, q)


def test_slerp_small_angle():
    start = Quaternion.identity()

    target = Quaternion.from_axis_angle(
        Vector3(0, 0, 1),
        1e-5,
    )

    middle = start.slerp(target, 0.5)

    expected = Quaternion.from_axis_angle(
        Vector3(0, 0, 1),
        5e-6,
    )

    assert middle.to_tuple() == pytest.approx(
        expected.to_tuple(),
        abs=1e-10,
    )


@pytest.mark.parametrize(
    "t",
    [-0.1, 1.1, float("nan")],
)
def test_invalid_slerp_parameter(t):
    with pytest.raises(ValueError):
        Quaternion.identity().slerp(
            Quaternion.identity(),
            t,
        )


def test_invalid_matrix():
    matrix = Matrix3((
        (-1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
    ))

    with pytest.raises(ValueError):
        Quaternion.from_matrix(matrix)


def test_invalid_quaternion():
    with pytest.raises(ValueError):
        Quaternion(float("nan"), 0, 0, 0)


def test_zero_rotation_axis():
    with pytest.raises(ValueError):
        Quaternion.from_axis_angle(
            Vector3(),
            math.pi / 2,
        )
