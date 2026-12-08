
"""Rotation matrices for two- and three-dimensional space."""

import math

from .matrix import Matrix2, Matrix3


def rotation_2d(angle: float) -> Matrix2:
    """Return a counterclockwise 2D rotation matrix."""

    c = math.cos(angle)
    s = math.sin(angle)

    return Matrix2((
        (c, -s),
        (s, c),
    ))


def rotation_x(angle: float) -> Matrix3:
    """Return a rotation matrix around the X-axis."""

    c = math.cos(angle)
    s = math.sin(angle)

    return Matrix3((
        (1, 0, 0),
        (0, c, -s),
        (0, s, c),
    ))


def rotation_y(angle: float) -> Matrix3:
    """Return a rotation matrix around the Y-axis."""

    c = math.cos(angle)
    s = math.sin(angle)

    return Matrix3((
        (c, 0, s),
        (0, 1, 0),
        (-s, 0, c),
    ))


def rotation_z(angle: float) -> Matrix3:
    """Return a rotation matrix around the Z-axis."""

    c = math.cos(angle)
    s = math.sin(angle)

    return Matrix3((
        (c, -s, 0),
        (s, c, 0),
        (0, 0, 1),
    ))


def is_rotation_matrix(
    matrix: Matrix2 | Matrix3,
    tolerance: float = 1e-9,
) -> bool:
    """Check whether a matrix represents a proper rotation."""

    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Tolerance must be positive and finite.")

    product = matrix.transpose() @ matrix
    identity = type(matrix).identity()

    orthogonal = all(
        math.isclose(
            actual,
            expected,
            rel_tol=0.0,
            abs_tol=tolerance,
        )
        for actual_row, expected_row in zip(
            product.rows, identity.rows
        )
        for actual, expected in zip(
            actual_row, expected_row
        )
    )

    determinant_valid = math.isclose(
        matrix.determinant(),
        1.0,
        rel_tol=0.0,
        abs_tol=tolerance,
    )

    return orthogonal and determinant_valid
