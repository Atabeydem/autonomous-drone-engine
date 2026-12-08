"""Mathematical foundations of ADE."""

from .vector2 import Vector2
from .vector3 import Vector3
from .matrix import Matrix2, Matrix3
from .rotation import (
    rotation_2d,
    rotation_x,
    rotation_y,
    rotation_z,
    is_rotation_matrix,
)
from .euler import EulerAngles
from .quaternion import Quaternion

__all__ = [
    "Vector2",
    "Vector3",
    "Matrix2",
    "Matrix3",
    "rotation_2d",
    "rotation_x",
    "rotation_y",
    "rotation_z",
    "is_rotation_matrix",
    "EulerAngles",
    "Quaternion",
]