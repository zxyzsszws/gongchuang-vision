"""Compatibility exports for debug preview data and overlay helpers."""
from .overlay_draw import (BLOB_COLORS, draw, draw_hud, draw_pose_trace,
                           hud_rect, region_motion_text)
from .preview import DebugView, PreviewData, data_from_perceive, hud_lines

__all__ = [
    "BLOB_COLORS", "PreviewData", "DebugView", "data_from_perceive",
    "hud_lines", "draw", "draw_hud", "draw_pose_trace", "hud_rect",
    "region_motion_text",
]
