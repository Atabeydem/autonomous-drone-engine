
"""Two-dimensional vector mathematics for ADE."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Vector2:
    """An immutable vector in two-dimensional space."""

    x: float = 0.0
    y: float = 0.0

    def __add__(self, other: Vector2) -> Vector2:
        return Vector2(
            self.x + other.x,
            self.y + other.y,
        )

    def __sub__(self, other: Vector2) -> Vector2:
        return Vector2(
            self.x - other.x,
            self.y - other.y,
        )

    def __mul__(self, scalar: float) -> Vector2:
        return Vector2(
            self.x * scalar,
            self.y * scalar,
        )

    def __rmul__(self, scalar: float) -> Vector2:
        return self * scalar

    def __truediv__(self, scalar: float) -> Vector2:
        if scalar == 0:
            raise ZeroDivisionError(
                "Cannot divide a vector by zero."
            )

        return Vector2(
            self.x / scalar,
            self.y / scalar,
        )

    def __neg__(self) -> Vector2:
        return Vector2(-self.x, -self.y)

    def magnitude_squared(self) -> float:
        return self.x ** 2 + self.y ** 2

    def magnitude(self) -> float:
        return math.hypot(self.x, self.y)

    def normalized(self) -> Vector2:
        length = self.magnitude()

        if length == 0:
            raise ValueError(
                "Cannot normalize a zero vector."
            )

        return self / length

    def dot(self, other: Vector2) -> float:
        return self.x * other.x + self.y * other.y

    def cross(self, other: Vector2) -> float:
        return self.x * other.y - self.y * other.x

    def distance_to(self, other: Vector2) -> float:
        return (self - other).magnitude()

    def angle(self) -> float:
        if self.x == 0 and self.y == 0:
            raise ValueError(
                "A zero vector has no direction."
            )

        return math.atan2(self.y, self.x)

    def rotated(self, angle: float) -> Vector2:
        cos_theta = math.cos(angle)
        sin_theta = math.sin(angle)

        return Vector2(
            self.x * cos_theta - self.y * sin_theta,
            self.x * sin_theta + self.y * cos_theta,
        )

    def to_tuple(self) -> tuple[float, float]:
        return self.x, self.y
