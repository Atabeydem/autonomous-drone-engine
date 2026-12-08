
"""Three-dimensional vector mathematics for ADE."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Vector3:
    """An immutable vector in three-dimensional space."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def __add__(self, other: Vector3) -> Vector3:
        return Vector3(
            self.x + other.x,
            self.y + other.y,
            self.z + other.z,
        )

    def __sub__(self, other: Vector3) -> Vector3:
        return Vector3(
            self.x - other.x,
            self.y - other.y,
            self.z - other.z,
        )

    def __mul__(self, scalar: float) -> Vector3:
        return Vector3(
            self.x * scalar,
            self.y * scalar,
            self.z * scalar,
        )

    def __rmul__(self, scalar: float) -> Vector3:
        return self * scalar

    def __truediv__(self, scalar: float) -> Vector3:
        if scalar == 0:
            raise ZeroDivisionError(
                "Cannot divide a vector by zero."
            )

        return Vector3(
            self.x / scalar,
            self.y / scalar,
            self.z / scalar,
        )

    def __neg__(self) -> Vector3:
        return Vector3(
            -self.x,
            -self.y,
            -self.z,
        )

    def magnitude_squared(self) -> float:
        return (
            self.x ** 2
            + self.y ** 2
            + self.z ** 2
        )

    def magnitude(self) -> float:
        return math.hypot(
            self.x,
            self.y,
            self.z,
        )

    def normalized(self) -> Vector3:
        length = self.magnitude()

        if length == 0:
            raise ValueError(
                "Cannot normalize a zero vector."
            )

        return self / length

    def dot(self, other: Vector3) -> float:
        return (
            self.x * other.x
            + self.y * other.y
            + self.z * other.z
        )

    def cross(self, other: Vector3) -> Vector3:
        return Vector3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def distance_to(self, other: Vector3) -> float:
        return (self - other).magnitude()

    def angle_to(self, other: Vector3) -> float:
        """Return the angle between two vectors in radians."""

        a = self.normalized()
        b = other.normalized()

        return math.atan2(
            a.cross(b).magnitude(),
            a.dot(b),
        )

    def to_tuple(self) -> tuple[float, float, float]:
        return self.x, self.y, self.z
