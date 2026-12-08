
"""Euler angle representation using ZYX rotation convention."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .matrix import Matrix3
from .rotation import (
    rotation_x,
    rotation_y,
    rotation_z,
    is_rotation_matrix,
)


@dataclass(frozen=True, slots=True)
class EulerAngles:
    """An immutable orientation represented in radians."""

    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0

    def __post_init__(self) -> None:
        if not all(
            math.isfinite(angle)
            for angle in self.to_tuple()
        ):
            raise ValueError("Euler angles must be finite.")

    @classmethod
    def from_degrees(
        cls,
        roll: float = 0.0,
        pitch: float = 0.0,
        yaw: float = 0.0,
    ) -> EulerAngles:
        """Create an orientation from angles in degrees."""

        return cls(
            math.radians(roll),
            math.radians(pitch),
            math.radians(yaw),
        )

    def to_degrees(self) -> tuple[float, float, float]:
        """Return roll, pitch and yaw in degrees."""

        return (
            math.degrees(self.roll),
            math.degrees(self.pitch),
            math.degrees(self.yaw),
        )

    def to_tuple(self) -> tuple[float, float, float]:
        """Return roll, pitch and yaw in radians."""

        return self.roll, self.pitch, self.yaw

    def to_matrix(self) -> Matrix3:
        """Convert Euler angles into a ZYX rotation matrix."""

        rx = rotation_x(self.roll)
        ry = rotation_y(self.pitch)
        rz = rotation_z(self.yaw)

        return rz @ ry @ rx

    def is_gimbal_locked(
        self,
        tolerance: float = 1e-9,
    ) -> bool:
        """Detect the Euler angle singularity."""

        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError(
                "Tolerance must be positive and finite."
            )

        return abs(math.cos(self.pitch)) <= tolerance

    @classmethod
    def from_matrix(cls, matrix: Matrix3) -> EulerAngles:
        """Extract a canonical ZYX Euler angle representation."""

        if not isinstance(matrix, Matrix3):
            raise TypeError("Expected a Matrix3 instance.")

        if not is_rotation_matrix(matrix):
            raise ValueError(
                "Expected a valid rotation matrix."
            )

        horizontal = math.hypot(
            matrix[0][0],
            matrix[1][0],
        )

        pitch = math.atan2(
            -matrix[2][0],
            horizontal,
        )

        if horizontal > 1e-9:
            roll = math.atan2(
                matrix[2][1],
                matrix[2][2],
            )

            yaw = math.atan2(
                matrix[1][0],
                matrix[0][0],
            )

        else:
            # Gimbal lock: choose roll = 0 as a
            # canonical representation.
            roll = 0.0

            yaw = math.atan2(
                -matrix[0][1],
                matrix[1][1],
            )

        return cls(roll, pitch, yaw)
