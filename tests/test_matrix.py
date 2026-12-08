
"""Unit tests for ADE matrix mathematics."""

import pytest

from ade.core import Matrix2, Matrix3, Vector2, Vector3


A = Matrix2(((1, 2), (3, 4)))

B = Matrix3((
    (1, 2, 3),
    (0, 1, 4),
    (5, 6, 0),
))


@pytest.mark.parametrize("matrix", [A, B])
def test_identity(matrix):
    identity = type(matrix).identity()

    assert matrix @ identity == matrix
    assert identity @ matrix == matrix


@pytest.mark.parametrize("matrix", [A, B])
def test_arithmetic(matrix):
    assert matrix + matrix == 2 * matrix == matrix * 2
    assert matrix - matrix == type(matrix).zero()


@pytest.mark.parametrize("matrix", [A, B])
def test_transpose(matrix):
    transposed = matrix.transpose()

    assert transposed[0][1] == matrix[1][0]
    assert transposed.transpose() == matrix


def test_matrix2_multiplication():
    assert A @ A == Matrix2((
        (7, 10),
        (15, 22),
    ))


def test_matrix3_multiplication():
    assert B @ B == Matrix3((
        (16, 22, 11),
        (20, 25, 4),
        (5, 16, 39),
    ))


def test_matrix2_vector():
    assert A @ Vector2(1, 2) == Vector2(5, 11)


def test_matrix3_vector():
    assert B @ Vector3(1, 2, 3) == Vector3(14, 14, 17)


@pytest.mark.parametrize(
    "matrix, expected",
    [(A, -2), (B, 1)],
)
def test_determinant(matrix, expected):
    assert matrix.determinant() == pytest.approx(expected)


@pytest.mark.parametrize("matrix", [A, B, 1e-9 * B])
def test_inverse(matrix):
    identity = type(matrix).identity()
    inverse = matrix.inverse()

    for product in (matrix @ inverse, inverse @ matrix):
        for actual, expected in zip(
            product.rows,
            identity.rows,
        ):
            assert actual == pytest.approx(
                expected,
                abs=1e-10,
            )


@pytest.mark.parametrize(
    "matrix",
    [
        Matrix2(((1, 2), (2, 4))),
        Matrix3.zero(),
    ],
)
def test_singular_inverse(matrix):
    with pytest.raises(ValueError):
        matrix.inverse()


def test_invalid_shape():
    with pytest.raises(ValueError):
        Matrix2(((1, 2, 3), (4, 5, 6)))


def test_dimension_mismatch():
    with pytest.raises(TypeError):
        A @ B

    with pytest.raises(TypeError):
        A @ Vector3(1, 2, 3)


def test_nearly_singular_inverse():
    with pytest.raises(ValueError):
        Matrix2(((1, 0), (0, 1e-14))).inverse()
