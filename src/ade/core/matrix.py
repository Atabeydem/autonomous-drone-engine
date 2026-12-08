
"""Small square matrices implemented without NumPy."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar, Self

from .vector2 import Vector2
from .vector3 import Vector3


Rows = tuple[tuple[float, ...], ...]


def _minor(rows: Rows, i: int, j: int) -> Rows:
    return tuple(
        tuple(value for c, value in enumerate(row) if c != j)
        for r, row in enumerate(rows) if r != i
    )


def _det(rows: Rows) -> float:
    if len(rows) == 1:
        return rows[0][0]

    return math.fsum(
        (-1) ** j * value * _det(_minor(rows, 0, j))
        for j, value in enumerate(rows[0])
    )


@dataclass(frozen=True, slots=True)
class _SquareMatrix:
    rows: Rows

    size: ClassVar[int]
    vector_type: ClassVar[type[Vector2] | type[Vector3]]

    def __post_init__(self) -> None:
        rows = tuple(
            tuple(float(v) for v in row)
            for row in self.rows
        )

        if len(rows) != self.size or any(
            len(r) != self.size for r in rows
        ):
            raise ValueError(
                f"Expected a {self.size}x{self.size} matrix."
            )

        if not all(
            math.isfinite(v)
            for row in rows
            for v in row
        ):
            raise ValueError("Matrix entries must be finite.")

        object.__setattr__(self, "rows", rows)

    @classmethod
    def identity(cls) -> Self:
        return cls(tuple(
            tuple(float(i == j) for j in range(cls.size))
            for i in range(cls.size)
        ))

    @classmethod
    def zero(cls) -> Self:
        return cls(tuple(
            (0.0,) * cls.size
            for _ in range(cls.size)
        ))

    def __getitem__(self, index: int) -> tuple[float, ...]:
        return self.rows[index]

    def __add__(self, other: Self) -> Self:
        if type(self) is not type(other):
            return NotImplemented

        return type(self)(tuple(
            tuple(a + b for a, b in zip(r, s))
            for r, s in zip(self.rows, other.rows)
        ))

    def __sub__(self, other: Self) -> Self:
        if type(self) is not type(other):
            return NotImplemented

        return self + (-1 * other)

    def __mul__(self, scalar: float) -> Self:
        if not isinstance(scalar, (int, float)):
            return NotImplemented

        return type(self)(tuple(
            tuple(scalar * v for v in row)
            for row in self.rows
        ))

    __rmul__ = __mul__

    def __matmul__(self, other):
        if type(self) is type(other):
            columns = other.transpose().rows

            return type(self)(tuple(
                tuple(
                    math.fsum(a * b for a, b in zip(row, col))
                    for col in columns
                )
                for row in self.rows
            ))

        if isinstance(other, self.vector_type):
            values = other.to_tuple()

            return self.vector_type(*(
                math.fsum(a * b for a, b in zip(row, values))
                for row in self.rows
            ))

        return NotImplemented

    def transpose(self) -> Self:
        return type(self)(tuple(zip(*self.rows)))

    def determinant(self) -> float:
        return _det(self.rows)

    def inverse(self) -> Self:
        scale = max(
            abs(v)
            for row in self.rows
            for v in row
        )

        if scale == 0:
            raise ValueError("Matrix is singular.")

        rows = tuple(
            tuple(v / scale for v in row)
            for row in self.rows
        )

        det = _det(rows)

        if abs(det) <= 1e-12:
            raise ValueError(
                "Matrix is singular or nearly singular."
            )

        # Transposed cofactor matrix (adjugate),
        # followed by undoing the scaling.
        return type(self)(tuple(
            tuple(
                ((-1) ** (i + j) * _det(_minor(rows, j, i)))
                / det / scale
                for j in range(self.size)
            )
            for i in range(self.size)
        ))


class Matrix2(_SquareMatrix):
    """A 2x2 matrix acting on Vector2 column vectors."""

    __slots__ = ()

    size = 2
    vector_type = Vector2


class Matrix3(_SquareMatrix):
    """A 3x3 matrix acting on Vector3 column vectors."""

    __slots__ = ()

    size = 3
    vector_type = Vector3
