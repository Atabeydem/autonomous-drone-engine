
"""Quaternion mathematics for 3D orientations."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .vector3 import Vector3
from .matrix import Matrix3
from .euler import EulerAngles
from .rotation import is_rotation_matrix


@dataclass(frozen=True, slots=True)
class Quaternion:
    """An immutable quaternion in scalar-first (w, x, y, z) order."""

    w: float = 1.0
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def __post_init__(self) -> None:
        if not all(
            math.isfinite(v) for v in self.to_tuple()
        ):
            raise ValueError("Quaternion components must be finite.")

    @classmethod
    def identity(cls) -> Quaternion:
        return cls()

    def __add__(self, other: Quaternion) -> Quaternion:
        return Quaternion(
            self.w + other.w,
            self.x + other.x,
            self.y + other.y,
            self.z + other.z,
        )

    def __neg__(self) -> Quaternion:
        return Quaternion(
            -self.w,
            -self.x,
            -self.y,
            -self.z,
        )

    def __mul__(
        self,
        other: Quaternion | float,
    ) -> Quaternion:

        if isinstance(other, (int, float)):
            return Quaternion(
                self.w * other,
                self.x * other,
                self.y * other,
                self.z * other,
            )

        if not isinstance(other, Quaternion):
            return NotImplemented

        aw, ax, ay, az = self.to_tuple()
        bw, bx, by, bz = other.to_tuple()

        return Quaternion(
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        )

    def __rmul__(self, scalar: float) -> Quaternion:
        return self * scalar

    def magnitude_squared(self) -> float:
        return sum(v * v for v in self.to_tuple())

    def magnitude(self) -> float:
        return math.hypot(*self.to_tuple())

    def normalized(self) -> Quaternion:
        scale = max(abs(v) for v in self.to_tuple())

        if scale == 0:
            raise ValueError("Cannot normalize a zero quaternion.")

        values = tuple(v / scale for v in self.to_tuple())
        length = math.hypot(*values)

        return Quaternion(*(v / length for v in values))

    def conjugate(self) -> Quaternion:
        return Quaternion(
            self.w,
            -self.x,
            -self.y,
            -self.z,
        )

    def inverse(self) -> Quaternion:
        scale = max(abs(v) for v in self.to_tuple())

        if scale == 0:
            raise ValueError("Cannot invert a zero quaternion.")

        scaled = Quaternion(
            *(v / scale for v in self.to_tuple())
        )

        norm_squared = scaled.magnitude_squared()

        return Quaternion(
            *(
                v / norm_squared / scale
                for v in scaled.conjugate().to_tuple()
            )
        )

    def dot(self, other: Quaternion) -> float:
        return math.fsum(
            a * b
            for a, b in zip(
                self.to_tuple(),
                other.to_tuple(),
            )
        )

    @classmethod
    def from_axis_angle(
        cls,
        axis: Vector3,
        angle: float,
    ) -> Quaternion:
        """Construct a rotation from an axis and radians."""

        if not math.isfinite(angle):
            raise ValueError("Angle must be finite.")

        unit_axis = axis.normalized()

        half = angle / 2
        s = math.sin(half)

        return cls(
            math.cos(half),
            unit_axis.x * s,
            unit_axis.y * s,
            unit_axis.z * s,
        ).normalized()

    @classmethod
    def from_euler(cls, angles: EulerAngles) -> Quaternion:
        """Convert ZYX Euler angles into a quaternion."""

        cr = math.cos(angles.roll / 2)
        sr = math.sin(angles.roll / 2)

        cp = math.cos(angles.pitch / 2)
        sp = math.sin(angles.pitch / 2)

        cy = math.cos(angles.yaw / 2)
        sy = math.sin(angles.yaw / 2)

        return cls(
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ).normalized()

    def to_euler(self) -> EulerAngles:
        return EulerAngles.from_matrix(self.to_matrix())

    def to_matrix(self) -> Matrix3:
        """Convert the normalized quaternion into a rotation matrix."""

        w, x, y, z = self.normalized().to_tuple()

        return Matrix3((
            (
                1 - 2 * (y * y + z * z),
                2 * (x * y - z * w),
                2 * (x * z + y * w),
            ),
            (
                2 * (x * y + z * w),
                1 - 2 * (x * x + z * z),
                2 * (y * z - x * w),
            ),
            (
                2 * (x * z - y * w),
                2 * (y * z + x * w),
                1 - 2 * (x * x + y * y),
            ),
        ))

    @classmethod
    def from_matrix(cls, matrix: Matrix3) -> Quaternion:
        """Convert a proper rotation matrix into a quaternion."""

        if not isinstance(matrix, Matrix3):
            raise TypeError("Expected a Matrix3 instance.")

        if not is_rotation_matrix(matrix):
            raise ValueError("Expected a valid rotation matrix.")

        m = matrix.rows
        trace = m[0][0] + m[1][1] + m[2][2]

        if trace > 0:
            s = 2 * math.sqrt(trace + 1)

            w = s / 4
            x = (m[2][1] - m[1][2]) / s
            y = (m[0][2] - m[2][0]) / s
            z = (m[1][0] - m[0][1]) / s

        elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
            s = 2 * math.sqrt(
                1 + m[0][0] - m[1][1] - m[2][2]
            )

            w = (m[2][1] - m[1][2]) / s
            x = s / 4
            y = (m[0][1] + m[1][0]) / s
            z = (m[0][2] + m[2][0]) / s

        elif m[1][1] > m[2][2]:
            s = 2 * math.sqrt(
                1 + m[1][1] - m[0][0] - m[2][2]
            )

            w = (m[0][2] - m[2][0]) / s
            x = (m[0][1] + m[1][0]) / s
            y = s / 4
            z = (m[1][2] + m[2][1]) / s

        else:
            s = 2 * math.sqrt(
                1 + m[2][2] - m[0][0] - m[1][1]
            )

            w = (m[1][0] - m[0][1]) / s
            x = (m[0][2] + m[2][0]) / s
            y = (m[1][2] + m[2][1]) / s
            z = s / 4

        return cls(w, x, y, z).normalized()

    def rotate(self, vector: Vector3) -> Vector3:
        """Rotate a 3D vector using quaternion multiplication."""

        q = self.normalized()

        p = Quaternion(
            0,
            vector.x,
            vector.y,
            vector.z,
        )

        result = q * p * q.conjugate()

        return Vector3(
            result.x,
            result.y,
            result.z,
        )

    def slerp(
        self,
        other: Quaternion,
        t: float,
    ) -> Quaternion:
        """Spherical linear interpolation along the shortest arc."""

        if not math.isfinite(t) or not 0 <= t <= 1:
            raise ValueError("Interpolation parameter must be in [0, 1].")

        a = self.normalized()
        b = other.normalized()

        dot = a.dot(b)

        # q and -q represent the same orientation.
        if dot < 0:
            b = -b
            dot = -dot

        dot = max(-1.0, min(1.0, dot))

        # Avoid numerical instability for small angles.
        if dot > 0.9995:
            return (
                a * (1 - t) + b * t
            ).normalized()

        theta = math.acos(dot)
        sin_theta = math.sin(theta)

        weight_a = math.sin((1 - t) * theta) / sin_theta
        weight_b = math.sin(t * theta) / sin_theta

        return (
            a * weight_a + b * weight_b
        ).normalized()

    def to_tuple(self) -> tuple[float, float, float, float]:
        return self.w, self.x, self.y, self.z
