"""Re-export de WavePacketAnimator desde animation2db.

Mantiene retrocompatibilidad con los scripts del apartado paper/ que
importaban ``from src.tools.animation2d import WavePacketAnimator``.
"""
from .animation2db import WavePacketAnimator  # noqa: F401

__all__ = ["WavePacketAnimator"]
