"""Concentric-ring target detection pipeline.

Public entry points:
- ``detect_targets(img_bgr, cfg, search_radius)``: all targets in full-image coords.
- ``pick_main(obs, center_px, min_rings)``: closest main target.
- ``build_pipeline(cfg, search_radius)``: assemble the configured chain.
"""
from .base import AlgorithmStep, Pipeline
from .context import (DEFAULT_ARC_MAX_AREA, DEFAULT_ARC_MAX_LEN,
                      DEFAULT_ARC_MIN_AREA, DEFAULT_ARC_MIN_ASPECT,
                      DEFAULT_GAUSSIAN_KSIZE, DEFAULT_GAUSSIAN_SIGMA,
                      DEFAULT_MIN_DARK, DEFAULT_MIN_DROP, DEFAULT_MIN_RINGS,
                      DEFAULT_OPEN_ITER, DEFAULT_OPEN_KSIZE, DEFAULT_PEAK_REL,
                      DEFAULT_PROFILE_ANGLE, DEFAULT_PROFILE_BANDS,
                      DEFAULT_PROFILE_MARGIN, DEFAULT_REFINE_ROUNDS,
                      DEFAULT_REFINE_STEP, DEFAULT_REFINE_TOP_K,
                      DEFAULT_RING_MERGE_PX, DEFAULT_ROI_MIN_PX,
                      DEFAULT_SEARCH_RADIUS, DEFAULT_SEED_SEP_PX,
                      DEFAULT_SEED_TOP, DEFAULT_THRESHOLD_BLOCK,
                      DEFAULT_THRESHOLD_C, DEFAULT_VOTE_BLUR, PALETTE,
                      Context, ProfileSampler, TargetObs)
from .drawing import circle, cross, label, plot_profiles, vote_heatmap
from .preprocess import AdaptiveThreshold, CropROI, GaussianBlur, LoadImage, MorphOpen
from .centers import (DetectRings, ExtractShortArcs, RefineCenters,
                      SampleProfiles, SelectPeaks, VoteCenters)
from .rings import (BuildTargets, MapResultsToFullImage, PickMainTarget,
                    pick_main)

__all__ = [
    "AlgorithmStep", "Pipeline", "Context", "TargetObs", "ProfileSampler",
    "circle", "cross", "label", "plot_profiles", "vote_heatmap",
    "LoadImage", "CropROI", "GaussianBlur", "AdaptiveThreshold", "MorphOpen",
    "ExtractShortArcs", "VoteCenters", "SelectPeaks", "RefineCenters",
    "SampleProfiles", "DetectRings", "BuildTargets", "PickMainTarget",
    "MapResultsToFullImage", "pick_main", "build_pipeline", "detect_targets",
]


def build_pipeline(cfg=None, search_radius=None) -> Pipeline:
    """Assemble the pipeline from config and a required search radius."""
    cfg = cfg or {}
    search = search_radius or cfg.get("search_radius")
    if not search:
        raise ValueError("build_pipeline needs search_radius")

    roi = cfg.get("roi") or {}
    sampler = ProfileSampler(search,
                             cfg.get("profile_angle", DEFAULT_PROFILE_ANGLE),
                             cfg.get("profile_bands", DEFAULT_PROFILE_BANDS))
    return (
        CropROI(bool(roi), roi.get("rect"), roi.get("relative", True),
                roi.get("min_px", DEFAULT_ROI_MIN_PX))
        | GaussianBlur(cfg.get("gaussian_ksize", DEFAULT_GAUSSIAN_KSIZE),
                       cfg.get("gaussian_sigma", DEFAULT_GAUSSIAN_SIGMA))
        | AdaptiveThreshold(cfg.get("threshold_block", DEFAULT_THRESHOLD_BLOCK),
                            cfg.get("threshold_c", DEFAULT_THRESHOLD_C))
        | MorphOpen(cfg.get("open_ksize", DEFAULT_OPEN_KSIZE),
                    cfg.get("open_iter", DEFAULT_OPEN_ITER))
        | ExtractShortArcs(cfg.get("arc_min_area", DEFAULT_ARC_MIN_AREA),
                           cfg.get("arc_max_area", DEFAULT_ARC_MAX_AREA),
                           cfg.get("arc_min_aspect", DEFAULT_ARC_MIN_ASPECT),
                           cfg.get("arc_max_len", DEFAULT_ARC_MAX_LEN))
        | VoteCenters(float(search[1]) + 10.0,
                      cfg.get("vote_blur", DEFAULT_VOTE_BLUR))
        | SelectPeaks(cfg.get("peak_rel", DEFAULT_PEAK_REL),
                      cfg.get("seed_sep_px", DEFAULT_SEED_SEP_PX),
                      cfg.get("seed_top", DEFAULT_SEED_TOP))
        | RefineCenters(sampler,
                        cfg.get("refine_step", DEFAULT_REFINE_STEP),
                        cfg.get("refine_rounds", DEFAULT_REFINE_ROUNDS),
                        cfg.get("refine_top_k", DEFAULT_REFINE_TOP_K))
        | SampleProfiles(sampler)
        | DetectRings(cfg.get("min_dark", DEFAULT_MIN_DARK),
                      cfg.get("min_drop", DEFAULT_MIN_DROP),
                      cfg.get("profile_margin", DEFAULT_PROFILE_MARGIN),
                      cfg.get("ring_merge_px", DEFAULT_RING_MERGE_PX))
        | BuildTargets(cfg.get("min_rings", DEFAULT_MIN_RINGS))
        | PickMainTarget(cfg.get("min_rings", DEFAULT_MIN_RINGS))
        | MapResultsToFullImage()
    )


def detect_targets(img_bgr, cfg=None, search_radius=None):
    """Detect all ring targets in full-image coordinates."""
    cfg = cfg or {}
    search = search_radius or cfg.get("search_radius")
    if not search:
        return []
    ctx = Context(src=img_bgr)
    build_pipeline(cfg, search_radius=search).invoke(ctx)
    return list(ctx.targets_full)
