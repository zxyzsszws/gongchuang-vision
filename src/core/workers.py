"""Task execution units used by ``MatchFSM``.

Each task owns its own polling/finalisation logic and logs measured values next
to the configured thresholds. Protocol framing stays in ``MatchFSM``.
"""
import struct

from ..algorithms.circle_pose import GRADE_BAD, CirclePose, solve_circle_pose
from ..algorithms.turntable import INCOMPLETE, OK
from ..algorithms.types import TurntableFrame
from ..core.protocol import ST_NOT_READY
from ..core.taskplan import TaskPlanError, build_task_plan, describe
from ..core.telemetry import log_event


class Message:
    """A validated request: task code + seq + payload (without task byte)."""

    __slots__ = ("task", "seq", "payload")

    def __init__(self, task, seq, payload):
        self.task, self.seq, self.payload = task, seq, payload


def _tag_task(solved, task):
    """Attach the request task code to a solved frame before publishing it."""
    try:
        solved.task = task
    except (AttributeError, TypeError):
        pass


def _readings_payload(readings):
    """Compact serialisable form of region readings for failure logs."""
    return [{
        "index": r.index, "color": r.color,
        "fraction": r.fraction,
        "runner_up": r.runner_up,
        "runner_up_fraction": r.runner_up_fraction,
        "inside_ratio": r.inside_ratio,
        "blob_center": r.blob_center,
    } for r in readings]


class Outcome:
    """Final result of a task job."""

    __slots__ = ("status", "payload", "event", "targets")

    def __init__(self, status, payload=b"", event=None, targets=None):
        self.status = status
        self.payload = payload
        self.event = event
        self.targets = targets


class Job:
    """A request waiting for a condition (scan retries / turntable stop)."""

    __slots__ = ("msg", "started", "timeout_s", "last_poll", "last_log")

    def __init__(self, msg, started, timeout_s):
        self.msg = msg
        self.started = started
        self.timeout_s = timeout_s
        self.last_poll = None
        self.last_log = None


class ScanJob(Job):
    __slots__ = ("_perceive", "_logger", "_publish",
                 "attempts", "last_text", "last_found")

    def __init__(self, msg, started, timeout_s, perceive, logger, publish=None):
        super().__init__(msg, started, timeout_s)
        self._perceive = perceive
        self._logger = logger
        self._publish = publish
        self.attempts = 0
        self.last_text = None
        self.last_found = 0

    def poll(self, now):
        solver = getattr(self._perceive, "qr_solve", None)
        solved = None
        if solver is not None:
            solved = solver()
            _tag_task(solved, self.msg.task)
            text = solved.qr_text
        else:
            text = self._perceive.qr()
        if solved is not None and self._publish is not None:
            self._publish(solved, now)
        self.attempts += 1
        self.last_text = text
        self.last_found = int(getattr(self._perceive, "last_qr_found", 0) or 0)
        elapsed = now - self.started
        source = getattr(self._perceive, "qr_detector_source", None)
        model_dir = getattr(self._perceive, "qr_model_dir", "")
        timeout_s = self.timeout_s

        if text:
            log_event(self._logger, "QR_RESULT", text=text,
                      found=self.last_found, model_dir=model_dir,
                      detector_source=source, elapsed_s=round(elapsed, 3),
                      timeout_s=timeout_s, attempts=self.attempts)
            try:
                plan = build_task_plan(text)
            except (TaskPlanError, ValueError) as exc:
                log_event(self._logger, "PLAN_REJECTED", reason=str(exc),
                          text=text, found=self.last_found,
                          elapsed_s=round(elapsed, 3), timeout_s=timeout_s)
                return Outcome(ST_NOT_READY, b"",
                               ("PLAN_REJECTED", str(exc), now))
            if not plan.usable:
                log_event(self._logger, "PLAN_UNUSABLE", plan=describe(plan),
                          text=text, found=self.last_found,
                          elapsed_s=round(elapsed, 3), timeout_s=timeout_s)
                return Outcome(ST_NOT_READY, b"",
                               ("PLAN_UNUSABLE", describe(plan), now))
            log_event(self._logger, "PLAN", plan=describe(plan),
                      status=plan.status, elapsed_s=round(elapsed, 3),
                      timeout_s=timeout_s, attempts=self.attempts)
            return Outcome(0, plan.to_bytes(), ("PLAN", describe(plan), now),
                           targets=(plan.batch1_colors, plan.batch2_colors))

        if elapsed >= timeout_s:
            log_event(self._logger, "SCAN_TIMEOUT",
                      elapsed_s=round(elapsed, 3), timeout_s=timeout_s,
                      attempts=self.attempts, last_found=self.last_found,
                      last_text=self.last_text, model_dir=model_dir,
                      detector_source=source)
            return Outcome(ST_NOT_READY, b"", ("SCAN_TIMEOUT", now))

        if self.last_log is None or now - self.last_log >= 0.25:
            self.last_log = now
            log_event(self._logger, "QR_SCAN_WAIT",
                      elapsed_s=round(elapsed, 3), timeout_s=timeout_s,
                      attempts=self.attempts, found=self.last_found,
                      text=self.last_text, model_dir=model_dir,
                      detector_source=source)
        return None


class TurntableJob(Job):
    __slots__ = ("_config", "_perceive", "_logger", "_publish", "_judge",
                 "_target", "last_frame_desc", "last_motion", "last_state",
                 "last_colors")

    def __init__(self, msg, started, timeout_s, config, perceive, logger,
                 judge, target, publish=None):
        super().__init__(msg, started, timeout_s)
        self._config = config
        self._perceive = perceive
        self._logger = logger
        self._publish = publish
        self._judge = judge
        self._target = int(target)
        self.last_frame_desc = None
        self.last_motion = None
        self.last_state = None
        self.last_colors = None
        judge.reset()

    def _thresholds(self):
        t = self._config.turntable
        return {
            "motion_on": t.motion_on, "motion_off": t.motion_off,
            "hold_s": t.hold_s, "move_hold_s": t.move_hold_s,
            "presence": t.presence,
            "min_fraction": t.min_fraction,
            "max_runner_up": t.max_runner_up,
            "min_inside_ratio": t.min_inside_ratio,
            "timeout_s": self.timeout_s,
        }

    def poll(self, now):
        solver = getattr(self._perceive, "turntable_solve", None)
        if solver is None:
            solver = getattr(self._perceive, "main_solve", None)
        got = None
        if solver is not None:
            solved = solver()
            _tag_task(solved, self.msg.task)
            if self._publish is not None:
                self._publish(solved, now)
            got = (solved.readings, solved.motion)
        else:
            got = self._perceive.turntable()
        if got is not None:
            readings, motion = got
            frame = TurntableFrame(t=now, readings=readings, motion=motion)
            verdict = self._judge.feed(frame, self._target)
            desc = self._judge.describe_frame(frame, verdict)
            self.last_frame_desc = desc
            self.last_motion = motion
            self.last_state = getattr(self._judge, "state", None)
            self.last_colors = tuple(int(r.color) for r in readings)
            elapsed = now - self.started
            if (verdict.state != "wait" or self.last_log is None
                    or now - self.last_log >= 0.25):
                self.last_log = now
                log_event(self._logger, "TURNTABLE_FRAME", target=self._target,
                          frame=desc, motion=motion,
                          threshold=self._thresholds(),
                          readings=_readings_payload(readings),
                          verdict=verdict.state,
                          elapsed_s=round(elapsed, 3),
                          timeout_s=self.timeout_s)
            if verdict.state == OK:
                log_event(self._logger, "PICK_REGION", target=self._target,
                          region=verdict.region, colors=verdict.colors,
                          frame=desc, threshold=self._thresholds(),
                          elapsed_s=round(elapsed, 3),
                          timeout_s=self.timeout_s)
                return Outcome(0, bytes((verdict.region,)),
                               ("PICK_REGION", self._target, verdict.region,
                                verdict.colors, now))
            if verdict.state == INCOMPLETE:
                log_event(self._logger, "TURNTABLE_INCOMPLETE",
                          target=self._target, matches=verdict.matches,
                          colors=verdict.colors, readings=_readings_payload(readings),
                          frame=desc, threshold=self._thresholds(),
                          elapsed_s=round(elapsed, 3),
                          timeout_s=self.timeout_s)
                return Outcome(ST_NOT_READY, b"",
                               ("TURNTABLE_INCOMPLETE", self._target,
                                verdict.matches, now))

        elapsed = now - self.started
        if elapsed >= self.timeout_s:
            log_event(self._logger, "TURNTABLE_TIMEOUT", target=self._target,
                      elapsed_s=round(elapsed, 3),
                      timeout_s=self.timeout_s,
                      seen_motion=self._judge.seen_motion,
                      last_motion=self.last_motion,
                      last_state=self.last_state,
                      last_colors=self.last_colors,
                      last_frame=self.last_frame_desc,
                      threshold=self._thresholds())
            return Outcome(ST_NOT_READY, b"",
                           ("TURNTABLE_TIMEOUT", self._target, now))
        return None


class PoseTask:
    """Immediate task-3 solver: three collinear circles -> (x, y, yaw)."""

    def __init__(self, config, perceive, logger, publish=None):
        self._config = config
        self._perceive = perceive
        self._logger = logger
        self._publish = publish

    def run(self, msg, now):
        l_mm, height_mm = struct.unpack("<HH", msg.payload[:4])
        circle = self._config.circle
        diff = circle.diff
        cam_h = float(height_mm) + diff[2]
        thresholds = {
            "r_mm": circle.r_mm, "spacing_mm": circle.spacing_mm,
            "radius_tol": circle.radius_tol,
            "spacing_tol": circle.spacing_tol,
            "collinear_tol_px": circle.collinear_tol_px,
            "scale_tol": circle.scale_tol, "diff": list(diff),
            "focal_px": circle.focal_px,
        }
        inputs = {"l_mm": int(l_mm), "h_mm": int(height_mm),
                  "diff_z": diff[2], "cam_h_mm": cam_h,
                  "seq": msg.seq}

        height_known = cam_h > 0.0
        focal_px = self._perceive.focal_px
        focal_ok = (isinstance(focal_px, (int, float))
                    and float(focal_px) > 0.0)
        if height_known and not focal_ok:
            log_event(self._logger, "POSE_NO_FOCAL", **inputs,
                      focal_px=focal_px, threshold=thresholds,
                      status=ST_NOT_READY)
            return (_no_pose("配置里没有 focal_px，认不出那三个圆"),
                    ("POSE_NO_FOCAL", msg.seq, now))
        focal_for_solver = float(focal_px) if focal_ok else 0.0

        solver = getattr(self._perceive, "pose_solve", None)
        if solver is None:
            solver = getattr(self._perceive, "main_solve", None)
        solved = None
        if solver is not None:
            solved = solver()
            _tag_task(solved, msg.task)
            targets = list(solved.targets or ())
            frame_size = solved.frame_size
        else:
            targets = list(self._perceive.targets() or ())
            frame_size = self._perceive.frame_size()
        pose = solve_circle_pose(
            targets, frame_size,
            r_mm=circle.r_mm, spacing_mm=circle.spacing_mm,
            focal_px=focal_for_solver, camera_height_mm=cam_h,
            arm_l_mm=float(l_mm), diff=diff,
            radius_tol=circle.radius_tol,
            spacing_tol=circle.spacing_tol,
            collinear_tol_px=circle.collinear_tol_px,
            scale_tol=circle.scale_tol,
            fallback_radius_range=self._config.target.get("search_radius"))
        if solved is not None and self._publish is not None:
            self._publish(solved, now, pose=pose)
        inputs["focal_px"] = float(focal_px) if focal_ok else None
        inputs["height_known"] = height_known
        target_rows = []
        for target, kept, why in pose.judged:
            center = getattr(target, "center", (0.0, 0.0))
            target_rows.append({
                "center": [round(float(center[0]), 1),
                           round(float(center[1]), 1)],
                "r_px": round(float(target.radius_px), 1),
                "rings": int(getattr(target, "ring_count", 0) or 0),
                "kept": bool(kept),
                "why": why,
            })
        actual = {
            "status": pose.status,
            "why": pose.detail.get("why", ""),
            "height_known": height_known,
            "x_mm": round(pose.x_mm, 2),
            "y_mm": round(pose.y_mm, 2),
            "yaw_deg": round(pose.yaw_deg, 3),
            "mm_per_px": round(pose.mm_per_px, 4),
            "grade": pose.grade,
            "rpx_pred": pose.detail.get("rpx_pred"),
            "rpx_lo": pose.detail.get("rpx_lo"),
            "rpx_hi": pose.detail.get("rpx_hi"),
            "rpx_mean": pose.detail.get("rpx_mean"),
            "scale_err": pose.detail.get("scale_err"),
            "spacing_px": pose.detail.get("spacing_px"),
            "collinear_off_px": pose.detail.get("collinear_off_px"),
            "targets": len(targets),
            "candidates": pose.detail.get("candidates"),
            "rejected": pose.detail.get("rejected"),
            "targets_detail": target_rows,
        }
        if pose.ok:
            log_event(self._logger, "POSE_OK", **inputs,
                      actual=actual, threshold=thresholds)

            event = ("POSE", round(pose.x_mm, 2), round(pose.y_mm, 2),
                     round(pose.yaw_deg, 3), pose.grade,
                     round(pose.mm_per_px, 4), msg.seq, now)
        else:
            log_event(self._logger, "POSE_FAIL", **inputs,
                      actual=actual, threshold=thresholds)
            event = ("POSE_FAIL", pose.status,
                     pose.detail.get("why", ""), msg.seq, now)
        return pose, event


def _no_pose(why="没有可用的依据"):
    return CirclePose(
        status=ST_NOT_READY, grade=GRADE_BAD,
        detail={"why": why})
