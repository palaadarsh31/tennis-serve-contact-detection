from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

try:
    import librosa
    _LIBROSA_OK = True
except Exception:
    _LIBROSA_OK = False

try:
    from scipy.signal import butter, sosfilt
    _SCIPY_SIGNAL_OK = True
except Exception:
    _SCIPY_SIGNAL_OK = False

Point = Tuple[float, float]


def _clip_prob(v: float) -> float:
    return float(np.clip(float(v), 0.0, 1.0))


def _safe_pct(arr: np.ndarray, q: float, default: float) -> float:
    arr = arr[np.isfinite(arr)]
    return float(np.percentile(arr, q)) if arr.size > 0 else default


def _dist(a: Point, b: Point) -> float:
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


def _angle(p1: Point, p2: Point, p3: Point) -> float:
    a, b, c = (np.array(x, dtype=np.float32) for x in (p1, p2, p3))
    ba, bc = a - b, c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom < 1e-6:
        return 0.0
    return float(np.degrees(np.arccos(float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)))))


# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------

@dataclass
class RacketVelocityConfig:
    """YOLO-based tennis racket velocity detector — primary hit signal."""
    enabled: bool = True
    model_name: str = "yolov8n.pt"
    # COCO class 38 = tennis racket (yolov8n trained on COCO)
    racket_class: int = 38
    conf: float = 0.10          # low conf to maximize racket recall
    stride: int = 1             # check every frame — racket moves fast
    device: str = "cpu"
    peak_distance_sec: float = 0.15   # min gap between racket-speed peaks
    peak_min_pct: float = 70.0        # speed percentile threshold
    use_racket_head: bool = True      # True = top of bbox (racket head), False = centroid


@dataclass
class PoseConfig:
    enabled: bool = True
    model_name: str = "yolov8n-pose.pt"
    conf_threshold: float = 0.20
    stride: int = 1
    max_players: int = 4
    assignment_ratio: float = 0.9
    min_keypoint_conf: float = 0.20
    imgsz: int = 960
    device: str = "cpu"


@dataclass
class AudioConfig:
    enabled: bool = True
    sr: int = 22050
    pre_max: int = 3
    post_max: int = 3
    pre_avg: int = 10
    post_avg: int = 10
    delta: float = 0.06
    wait: int = 8
    min_strength_pct: float = 55.0
    # High-frequency band for racket-string impact detection (Hz)
    hf_fmin: float = 3000.0
    hf_fmax: float = 8000.0


@dataclass
class RefinementConfig:
    fusion_window_seconds: float = 0.20
    dedup_window_seconds: float = 0.70
    swing_only_missing_ratio: float = 0.35
    trajectory_only_visible_ratio: float = 0.45
    min_confidence: float = 0.45
    min_conf_fusion3: float = 0.50
    min_conf_fusion2: float = 0.76
    min_conf_trajectory: float = 0.98   # effectively disabled (legacy)
    min_conf_swing: float = 0.98        # effectively disabled
    min_conf_swing_lost: float = 0.99
    swing_only_min_score: float = 0.90
    swing_only_strict_gap_seconds: float = 0.18
    calibration_slope: float = 4.2


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class HitEvent:
    frame: int
    timestamp_sec: float
    evidence: str
    confidence: float
    nearest_racket_frame: Optional[int]
    nearest_swing_frame: Optional[int]
    nearest_audio_frame: Optional[int]


@dataclass
class VideoResult:
    video_name: str
    video_path: str
    fps: float
    frame_count: int
    hits: List[HitEvent]
    racket_candidates: Dict[int, float]
    swing_candidates: Dict[int, float]
    audio_candidates: Dict[int, float]

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for idx, h in enumerate(self.hits, 1):
            rows.append({
                "video_name": self.video_name,
                "video_path": self.video_path,
                "hit_index": idx,
                "hit_frame": h.frame,
                "hit_timestamp_sec": round(h.timestamp_sec, 3),
                "evidence": h.evidence,
                "confidence": round(_clip_prob(h.confidence), 4),
                "nearest_racket_frame": h.nearest_racket_frame,
                "nearest_swing_frame": h.nearest_swing_frame,
                "nearest_audio_frame": h.nearest_audio_frame,
            })
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Racket velocity detector — primary hit signal (replaces ball trajectory)
# Uses YOLO class 38 (tennis racket) and tracks racket head speed
# ---------------------------------------------------------------------------

class RacketVelocityDetector:
    """Detects hits by tracking racket head velocity peaks via YOLO class 38."""

    # COCO class 38 = tennis racket
    RACKET_CLASS = 38

    def __init__(self, cfg: RacketVelocityConfig):
        self.cfg = cfg
        self._model: Optional[object] = None
        if cfg.enabled and YOLO is not None:
            try:
                self._model = YOLO(cfg.model_name)
            except Exception:
                pass

    def detect(self, video_path: str, fps: float) -> Dict[int, float]:
        if not self.cfg.enabled or self._model is None:
            return {}

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {}

        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        diag = math.hypot(W, H)

        fi = 0
        positions: Dict[int, Point] = {}

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if fi % max(1, self.cfg.stride) == 0:
                try:
                    results = self._model.predict(
                        source=frame, conf=self.cfg.conf,
                        classes=[self.RACKET_CLASS],
                        device=self.cfg.device, verbose=False,
                    )
                    boxes = results[0].boxes
                    if boxes is not None and len(boxes) > 0:
                        confs = boxes.conf.cpu().numpy()
                        best = int(np.argmax(confs))
                        xyxy = boxes.xyxy[best].cpu().numpy()
                        cx = float((xyxy[0] + xyxy[2]) / 2)
                        # Track racket head (top of bbox) — moves fastest at contact
                        cy = float(xyxy[1]) if self.cfg.use_racket_head else float((xyxy[1] + xyxy[3]) / 2)
                        positions[fi] = (cx, cy)
                except Exception:
                    pass
            fi += 1

        cap.release()

        if len(positions) < 4:
            return {}

        # Compute per-frame racket head speed (pixels/frame, normalized by diagonal)
        frames = sorted(positions.keys())
        raw_speeds: Dict[int, float] = {}
        for i in range(1, len(frames)):
            f0, f1 = frames[i - 1], frames[i]
            dt = max(1, f1 - f0)
            dist = _dist(positions[f0], positions[f1])
            speed = dist / dt / max(1.0, diag)
            # Attribute to the later frame where velocity is "arriving"
            raw_speeds[f1] = max(raw_speeds.get(f1, 0.0), speed)

        if len(raw_speeds) < 3:
            return {}

        speed_frames = np.array(sorted(raw_speeds.keys()), dtype=np.int32)
        speed_vals = np.array([raw_speeds[f] for f in speed_frames], dtype=np.float32)

        # Smooth speed signal slightly to reduce single-frame noise
        if speed_vals.shape[0] >= 5:
            w = 5
            speed_vals = np.convolve(speed_vals, np.ones(w) / w, mode='same')

        med = float(np.median(speed_vals))
        mad = float(np.median(np.abs(speed_vals - med)) + 1e-6)
        thr = max(med + 1.5 * mad, _safe_pct(speed_vals, self.cfg.peak_min_pct, med))

        dist_frames = max(2, int(round(self.cfg.peak_distance_sec * fps)))
        peaks, props = find_peaks(speed_vals, height=thr, distance=dist_frames)

        if len(peaks) == 0:
            return {}

        peak_heights = speed_vals[peaks]
        max_h = float(np.max(peak_heights)) + 1e-6
        min_frame = max(3, int(fps * 0.3))   # skip first 0.3s — detector not stable yet
        out: Dict[int, float] = {}
        for pi in peaks:
            f = int(speed_frames[pi])
            if f < min_frame:
                continue
            norm = float(np.clip(speed_vals[pi] / max_h, 0.0, 1.0))
            out[f] = norm

        return out


# ---------------------------------------------------------------------------
# Audio onset detector — broadband spectral flux
# ---------------------------------------------------------------------------

class AudioOnsetDetector:
    def __init__(self, cfg: AudioConfig):
        self.cfg = cfg

    def detect(self, video_path: str, fps: float) -> Dict[int, float]:
        if not self.cfg.enabled or not _LIBROSA_OK:
            return {}
        try:
            y, sr = librosa.load(video_path, sr=self.cfg.sr, mono=True)
        except Exception:
            return {}
        if y is None or y.size < sr * 0.1:
            return {}
        try:
            env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=512)
            af = librosa.onset.onset_detect(
                onset_envelope=env, sr=sr, hop_length=512,
                pre_max=self.cfg.pre_max, post_max=self.cfg.post_max,
                pre_avg=self.cfg.pre_avg, post_avg=self.cfg.post_avg,
                delta=self.cfg.delta, wait=self.cfg.wait, units="frames",
            )
        except Exception:
            return {}
        if af.size == 0:
            return {}
        strengths = env[af]
        thr = _safe_pct(strengths, self.cfg.min_strength_pct, float(np.median(strengths)))
        hop_dur = 512.0 / sr
        result: Dict[int, float] = {}
        for a, s in zip(af, strengths):
            if s < thr:
                continue
            vf = int(round(float(a) * hop_dur * fps))
            norm = float(np.clip(s / (float(np.max(env)) + 1e-6), 0.0, 1.0))
            result[vf] = max(result.get(vf, 0.0), norm)
        return result


# ---------------------------------------------------------------------------
# High-frequency audio detector — 3-8 kHz bandpass for racket-string impact
# ---------------------------------------------------------------------------

class HighFreqAudioDetector:
    """Bandpass-filtered audio detector targeting racket-string impact transients (3-8 kHz)."""

    def __init__(self, cfg: AudioConfig):
        self.cfg = cfg

    def detect(self, video_path: str, fps: float) -> Dict[int, float]:
        if not self.cfg.enabled or not _LIBROSA_OK or not _SCIPY_SIGNAL_OK:
            return {}
        try:
            y, sr = librosa.load(video_path, sr=self.cfg.sr, mono=True)
        except Exception:
            return {}
        if y is None or y.size < sr * 0.1:
            return {}

        try:
            nyq = sr / 2.0
            lo = self.cfg.hf_fmin / nyq
            hi = min(self.cfg.hf_fmax / nyq, 0.99)
            if lo >= hi:
                return {}
            sos = butter(4, [lo, hi], btype='bandpass', output='sos')
            y_hf = sosfilt(sos, y)

            env = librosa.onset.onset_strength(y=y_hf, sr=sr, hop_length=512)
            af = librosa.onset.onset_detect(
                onset_envelope=env, sr=sr, hop_length=512,
                pre_max=self.cfg.pre_max, post_max=self.cfg.post_max,
                pre_avg=self.cfg.pre_avg, post_avg=self.cfg.post_avg,
                delta=self.cfg.delta, wait=self.cfg.wait, units="frames",
            )
        except Exception:
            return {}

        if af.size == 0:
            return {}

        strengths = env[af]
        thr = _safe_pct(strengths, self.cfg.min_strength_pct, float(np.median(strengths)))
        hop_dur = 512.0 / sr
        result: Dict[int, float] = {}
        for a, s in zip(af, strengths):
            if s < thr:
                continue
            vf = int(round(float(a) * hop_dur * fps))
            norm = float(np.clip(s / (float(np.max(env)) + 1e-6), 0.0, 1.0))
            result[vf] = max(result.get(vf, 0.0), norm)
        return result


def _merge_audio_dicts(
    broadband: Dict[int, float],
    highfreq: Dict[int, float],
    merge_window: int = 3,
) -> Dict[int, float]:
    """Combine broadband and high-frequency audio detections.

    A high-freq hit near a broadband onset boosts the score (both sensors agree).
    A high-freq hit with no broadband nearby is still included (racket-string transient).
    """
    merged = dict(broadband)
    for f, s in highfreq.items():
        # Check if broadband has a nearby onset
        nearby = any(abs(f - bf) <= merge_window for bf in broadband)
        boost = 0.25 if nearby else 0.0
        merged[f] = max(merged.get(f, 0.0), min(1.0, s + boost))
    return merged


# ---------------------------------------------------------------------------
# Pose swing detector
# ---------------------------------------------------------------------------

@dataclass
class _PlayerState:
    center: Point; lw: Point; rw: Point
    la: float; ra: float; torso: float; frame: int


class PoseSwingDetector:
    LS, RS, LE, RE, LW, RW, LH, RH = 5, 6, 7, 8, 9, 10, 11, 12

    def __init__(self, cfg: PoseConfig):
        self.cfg = cfg
        self.model = None
        if not cfg.enabled or YOLO is None:
            self.cfg.enabled = False
            return
        try:
            self.model = YOLO(cfg.model_name)
        except Exception:
            self.cfg.enabled = False

    def _valid(self, kps: np.ndarray, i: int) -> bool:
        return bool(kps[i, 2] >= self.cfg.min_keypoint_conf)

    def _parse(self, result) -> List[dict]:
        people = []
        if result.keypoints is None or result.boxes is None:
            return people
        kp = result.keypoints.data.detach().cpu().numpy()
        boxes = result.boxes.data.detach().cpu().numpy()
        req = [self.LS, self.RS, self.LE, self.RE, self.LW, self.RW, self.LH, self.RH]
        for i in range(kp.shape[0]):
            row = kp[i]
            conf = float(boxes[i, 4]) if boxes.shape[1] >= 5 else 0.0
            if conf < self.cfg.conf_threshold:
                continue
            if not all(self._valid(row, j) for j in req):
                continue
            def pt(j): return (float(row[j, 0]), float(row[j, 1]))
            ls, rs = pt(self.LS), pt(self.RS)
            le, re = pt(self.LE), pt(self.RE)
            lw, rw = pt(self.LW), pt(self.RW)
            lh, rh = pt(self.LH), pt(self.RH)
            sc = ((ls[0]+rs[0])/2, (ls[1]+rs[1])/2)
            hc = ((lh[0]+rh[0])/2, (lh[1]+rh[1])/2)
            torso = max(8.0, _dist(sc, hc))
            people.append({
                "center": ((sc[0]+hc[0])/2, (sc[1]+hc[1])/2),
                "torso": torso, "lw": lw, "rw": rw,
                "la": _angle(ls, le, lw), "ra": _angle(rs, re, rw), "conf": conf,
            })
        people.sort(key=lambda d: d["conf"], reverse=True)
        return people[:self.cfg.max_players]

    def detect(self, video_path: str, fps: float) -> Dict[int, float]:
        if not self.cfg.enabled or self.model is None:
            return {}
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {}
        fi = 0; next_id = 0
        states: Dict[int, _PlayerState] = {}
        raw: Dict[int, float] = {}
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if fi % max(1, self.cfg.stride) != 0:
                fi += 1; continue
            try:
                pred = self.model.predict(source=frame, conf=self.cfg.conf_threshold,
                    imgsz=self.cfg.imgsz, device=self.cfg.device, verbose=False)
            except Exception:
                fi += 1; continue
            if not pred:
                fi += 1; continue
            people = self._parse(pred[0])
            if not people:
                fi += 1; continue
            assigned: Dict[int, dict] = {}
            used: set = set()
            for p in people:
                best_id, best_d = None, float("inf")
                for pid, st in states.items():
                    if pid in used:
                        continue
                    lim = self.cfg.assignment_ratio * max(st.torso, float(p["torso"]))
                    d = _dist(p["center"], st.center)
                    if d < lim and d < best_d:
                        best_d, best_id = d, pid
                if best_id is None:
                    best_id = next_id; next_id += 1
                used.add(best_id); assigned[best_id] = p
            peak = 0.0
            next_states: Dict[int, _PlayerState] = {}
            for pid, p in assigned.items():
                st = states.get(pid)
                if st is not None:
                    dt = max(1, fi - st.frame)
                    torso = float(p["torso"])
                    sl = _dist(p["lw"], st.lw) / dt / max(1.0, torso)
                    sr_ = _dist(p["rw"], st.rw) / dt / max(1.0, torso)
                    wrist_spd = max(sl, sr_)
                    adelta = max(abs(p["la"]-st.la), abs(p["ra"]-st.ra)) / 180.0
                    if wrist_spd > 0.015:
                        peak = max(peak, wrist_spd + 0.35 * adelta)
                next_states[pid] = _PlayerState(
                    center=p["center"], lw=p["lw"], rw=p["rw"],
                    la=p["la"], ra=p["ra"], torso=p["torso"], frame=fi)
            if peak > 0:
                raw[fi] = peak
            states = next_states; fi += 1
        cap.release()
        if not raw:
            return {}
        frames = np.array(sorted(raw), dtype=np.int32)
        scores = np.array([raw[f] for f in frames], dtype=np.float32)
        med = float(np.median(scores))
        mad = float(np.median(np.abs(scores - med)) + 1e-6)
        thr = max(med + 2.5 * mad, _safe_pct(scores, 85, med))
        high_thr = max(med + 3.2 * mad, _safe_pct(scores, 94, thr))
        out: Dict[int, float] = {}
        for i, f in enumerate(frames):
            sc = float(scores[i])
            if sc < thr:
                continue
            lo, hi = max(0, i-1), min(scores.shape[0], i+2)
            if sc < float(np.max(scores[lo:hi])):
                continue
            if out:
                pf = next(reversed(out))
                if f - pf < max(2, int(round(0.08 * fps))):
                    if sc > out[pf]:
                        del out[pf]
                    else:
                        continue
            out[int(f)] = sc + (0.20 if sc >= high_thr else 0.0)
        return out


# ---------------------------------------------------------------------------
# Professional visualizer — Twitter/social-media quality output
# ---------------------------------------------------------------------------

TRAIL_LENGTH = 22
HIT_FLASH_FRAMES = 18


def _draw_trail(
    frame: np.ndarray,
    trail: List[Tuple[int, int, bool]],
) -> None:
    """Draw a comet-streak trail — tapered line with a tiny dot head, not individual blobs."""
    n = len(trail)
    if n < 2:
        return
    # Draw line segments between consecutive trail points, fading oldest→newest
    for i in range(1, n):
        alpha = i / (n - 1)          # 0=oldest segment, 1=newest
        g = int(230 * alpha)
        r = int(180 + 75 * (1 - alpha))
        color = (0, g, r)            # BGR: red→yellow-green
        thickness = max(1, int(1 + 2 * alpha))
        pt1 = (trail[i - 1][0], trail[i - 1][1])
        pt2 = (trail[i][0], trail[i][1])
        cv2.line(frame, pt1, pt2, color, thickness, lineType=cv2.LINE_AA)
    # Small dot at the newest position only
    tx, ty, _ = trail[-1]
    cv2.circle(frame, (tx, ty), 4, (0, 255, 180), -1, lineType=cv2.LINE_AA)


def _draw_ball_marker(frame: np.ndarray, x: int, y: int, obs: bool) -> None:
    color = (0, 255, 160) if obs else (0, 140, 255)
    r = 10
    cv2.circle(frame, (x, y), r, color, 2, lineType=cv2.LINE_AA)
    cv2.line(frame, (x-r-4, y), (x+r+4, y), color, 1, lineType=cv2.LINE_AA)
    cv2.line(frame, (x, y-r-4), (x, y+r+4), color, 1, lineType=cv2.LINE_AA)
    if obs:
        cv2.circle(frame, (x, y), 3, color, -1, lineType=cv2.LINE_AA)


def _draw_hit_flash(frame: np.ndarray, age: int, hit_label: str, conf: float) -> None:
    h, w = frame.shape[:2]
    alpha = max(0.0, 1.0 - age / HIT_FLASH_FRAMES)

    border = int(12 * alpha)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w-1, h-1), (0, 0, 255), border * 2)
    cv2.addWeighted(overlay, alpha * 0.75, frame, 1 - alpha * 0.75, 0, frame)

    if age < HIT_FLASH_FRAMES // 2:
        font = cv2.FONT_HERSHEY_DUPLEX
        text = "CONTACT!"
        scale = min(w, h) / 400.0
        thickness = max(2, int(scale * 3))
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        tx = (w - tw) // 2
        ty = h // 3
        cv2.putText(frame, text, (tx+3, ty+3), font, scale, (0, 0, 0), thickness+2, cv2.LINE_AA)
        r_val = int(255 * alpha)
        cv2.putText(frame, text, (tx, ty), font, scale, (80, 80, r_val), thickness, cv2.LINE_AA)

        bar_w = int(tw * conf)
        by = ty + 20
        cv2.rectangle(frame, (tx, by), (tx + tw, by + 8), (50, 50, 50), -1)
        cv2.rectangle(frame, (tx, by), (tx + bar_w, by + 8), (0, 200, 100), -1)
        conf_text = f"conf {conf:.0%}"
        cv2.putText(frame, conf_text, (tx, by + 24), cv2.FONT_HERSHEY_SIMPLEX,
                    scale * 0.55, (200, 200, 200), 1, cv2.LINE_AA)


def _draw_hud(
    frame: np.ndarray,
    fi: int,
    fps: float,
    hit_count: int,
    total_frames: int,
) -> None:
    h, w = frame.shape[:2]
    progress = fi / max(1, total_frames - 1)
    bar_x2 = int(w * progress)
    cv2.rectangle(frame, (0, h-6), (w, h), (30, 30, 30), -1)
    cv2.rectangle(frame, (0, h-6), (bar_x2, h), (0, 200, 120), -1)

    panel_h = 68
    panel_w = 210
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    font = cv2.FONT_HERSHEY_DUPLEX
    t = fi / max(fps, 1.0)
    cv2.putText(frame, f"{t:.2f}s", (10, 24), font, 0.62, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(frame, f"HITS: {hit_count}", (10, 52), font, 0.72,
                (0, 220, 120) if hit_count > 0 else (160, 160, 160), 2, cv2.LINE_AA)


def annotate_video(
    video_path: str,
    out_path: str,
    hits: Sequence[HitEvent],
) -> None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    hit_frames = {h.frame: h for h in hits}

    last_hit_age: int = 999
    last_hit_event: Optional[HitEvent] = None
    hit_count_so_far = 0
    fi = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if fi in hit_frames:
            hit_count_so_far += 1
            last_hit_age = 0
            last_hit_event = hit_frames[fi]

        if last_hit_age < HIT_FLASH_FRAMES and last_hit_event is not None:
            _draw_hit_flash(frame, last_hit_age, last_hit_event.evidence,
                           last_hit_event.confidence)
        _draw_hud(frame, fi, fps, hit_count_so_far, total_frames)

        writer.write(frame)
        last_hit_age += 1
        fi += 1

    cap.release()
    writer.release()


# ---------------------------------------------------------------------------
# Main detector
# ---------------------------------------------------------------------------

class HitDetector:
    def __init__(
        self,
        racket_cfg: Optional[RacketVelocityConfig] = None,
        pose_cfg: Optional[PoseConfig] = None,
        audio_cfg: Optional[AudioConfig] = None,
        refine_cfg: Optional[RefinementConfig] = None,
    ):
        self.racket = RacketVelocityDetector(racket_cfg or RacketVelocityConfig())
        self.pose = PoseSwingDetector(pose_cfg or PoseConfig())
        self.audio = AudioOnsetDetector(audio_cfg or AudioConfig())
        self.hf_audio = HighFreqAudioDetector(audio_cfg or AudioConfig())
        self.rc = refine_cfg or RefinementConfig()

    def _norm(self, d: Dict[int, float]) -> Dict[int, float]:
        if not d:
            return {}
        vals = np.array(list(d.values()), dtype=np.float32)
        lo, hi = float(np.min(vals)), float(np.max(vals))
        if hi - lo < 1e-6:
            return {k: 1.0 for k in d}
        return {k: float((v-lo)/(hi-lo)) for k, v in d.items()}

    def _calibrate(self, raw: float, evidence: str) -> float:
        centers = {
            "racket+swing+audio": 0.80,
            "racket+swing": 0.75,
            "swing+audio": 0.68,
            "racket+audio": 0.65,
            "swing": 0.58,
            "racket": 0.50,
        }
        c = centers.get(evidence, 0.70)
        z = self.rc.calibration_slope * (raw - c)
        return float(np.clip(1.0 / (1.0 + math.exp(-z)), 0.0, 1.0))

    def _min_conf(self, evidence: str) -> float:
        return {
            "racket+swing+audio": self.rc.min_conf_fusion3,
            "racket+swing": self.rc.min_conf_fusion2,
            "swing+audio": self.rc.min_conf_swing,
            "racket+audio": self.rc.min_conf_fusion2,
            "swing": self.rc.min_conf_swing,
            "racket": self.rc.min_conf_trajectory,
        }.get(evidence, self.rc.min_confidence)

    def _refine(
        self,
        racket: Dict[int, float],
        swing: Dict[int, float],
        audio: Dict[int, float],
        fps: float,
    ) -> List[HitEvent]:
        fw = max(2, int(round(self.rc.fusion_window_seconds * fps)))
        dw = max(2, int(round(self.rc.dedup_window_seconds * fps)))
        rn, sn, an = self._norm(racket), self._norm(swing), self._norm(audio)
        rf, sf, af = sorted(racket), sorted(swing), sorted(audio)

        def near(frame: int, frames: List[int], w: int) -> Optional[int]:
            best, bd = None, w + 1
            for f in frames:
                d = abs(f - frame)
                if d <= w and d < bd:
                    bd, best = d, f
            return best

        cands: List[Tuple[int, str, float, Optional[int], Optional[int], Optional[int]]] = []
        used_sw: set = set()
        used_au: set = set()

        # Primary anchor: racket velocity peaks
        for r in rf:
            ns = near(r, sf, fw)
            na = near(r, af, fw)
            if ns is not None and na is not None:
                used_sw.add(ns); used_au.add(na)
                # Tight-alignment bonus: all 3 signals within 3 frames = genuine synchrony
                alignment = max(abs(r - ns), abs(r - na))
                tight_bonus = 0.10 if alignment <= 3 else 0.0
                score = 0.50 + 0.35*rn.get(r,0) + 0.35*sn.get(ns,0) + 0.30*an.get(na,0) + tight_bonus
                cands.append((r, "racket+swing+audio", score, r, ns, na))
            elif ns is not None:
                used_sw.add(ns)
                score = 0.55 + 0.45*rn.get(r,0) + 0.45*sn.get(ns,0)
                cands.append((r, "racket+swing", score, r, ns, None))
            elif na is not None:
                used_au.add(na)
                score = 0.45 + 0.50*rn.get(r,0) + 0.35*an.get(na,0)
                cands.append((r, "racket+audio", score, r, None, na))
            # racket-only is too noisy — skip

        # swing+audio: only when swing is strong AND audio is clear, no nearby racket peak
        for s in sf:
            if s in used_sw:
                continue
            ss = sn.get(s, 0.0)
            na = near(s, [a for a in af if a not in used_au], fw)
            if na is not None and ss >= 0.60:
                used_au.add(na)
                cands.append((s, "swing+audio", 0.45+0.55*ss+0.30*an.get(na,0), None, s, na))
        # swing-only and audio-only are too unreliable — not reported

        if not cands:
            return []

        calibrated = []
        for frame, label, raw, rf_, sf_, af_ in cands:
            conf = self._calibrate(raw, label)
            if conf >= max(self.rc.min_confidence, self._min_conf(label)):
                calibrated.append((frame, label, conf, rf_, sf_, af_))
        calibrated.sort(key=lambda r: r[0])

        merged = []
        cluster: List = []
        for row in calibrated:
            if not cluster or row[0] - cluster[-1][0] <= dw:
                cluster.append(row)
            else:
                merged.append(max(cluster, key=lambda r: r[2]))
                cluster = [row]
        if cluster:
            merged.append(max(cluster, key=lambda r: r[2]))

        # Absorb 2-signal (racket+swing) events within 1.5s of a 3-signal event.
        absorb_window = int(fps * 1.5)
        triple_frames = [r[0] for r in merged if r[1] == "racket+swing+audio"]
        final: List = []
        for row in merged:
            if row[1] == "racket+swing":
                near_triple = any(abs(row[0] - tf) <= absorb_window for tf in triple_frames)
                if near_triple:
                    continue
            final.append(row)

        return [
            HitEvent(
                frame=int(fr), timestamp_sec=float(fr / max(1e-6, fps)),
                evidence=lb, confidence=_clip_prob(sc),
                nearest_racket_frame=rf_,
                nearest_swing_frame=sf_,
                nearest_audio_frame=af_,
            )
            for fr, lb, sc, rf_, sf_, af_ in final
        ]

    def detect(self, video_path: str, annotate_path: Optional[str] = None) -> VideoResult:
        name = Path(video_path).name

        # Get video metadata directly — no ball tracker needed
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()

        # Racket velocity — primary hit signal
        print(f"  [racket-vel]    {name}")
        racket = self.racket.detect(video_path, fps)
        if not racket:
            print(f"  [racket-vel]    WARNING: no racket detections in {name} — YOLO class 38 missed")

        # Pose swing — confirmation signal
        print(f"  [pose]          {name}")
        swing = self.pose.detect(video_path, fps)

        # Audio — broadband + high-frequency combined
        print(f"  [audio]         {name}")
        broadband = self.audio.detect(video_path, fps)
        hf = self.hf_audio.detect(video_path, fps)
        merge_win = max(2, int(round(0.05 * fps)))
        audio = _merge_audio_dicts(broadband, hf, merge_win)

        hits = self._refine(racket, swing, audio, fps)

        if annotate_path:
            print(f"  [annotate]      {name}")
            annotate_video(video_path, annotate_path, hits)

        return VideoResult(
            video_name=name, video_path=str(video_path),
            fps=fps, frame_count=fc,
            hits=hits, racket_candidates=racket,
            swing_candidates=swing, audio_candidates=audio,
        )


# ---------------------------------------------------------------------------
# Batch + CLI
# ---------------------------------------------------------------------------

def run_batch(
    videos: Sequence[str],
    output_dir: str = "outputs",
    annotate: bool = True,
    disable_pose: bool = False,
    disable_audio: bool = False,
    disable_racket: bool = False,
    pose_model: str = "yolov8n-pose.pt",
) -> List[VideoResult]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    detector = HitDetector(
        racket_cfg=RacketVelocityConfig(enabled=not disable_racket),
        pose_cfg=PoseConfig(enabled=not disable_pose, model_name=pose_model),
        audio_cfg=AudioConfig(enabled=not disable_audio),
    )

    results: List[VideoResult] = []
    for vp in videos:
        if not Path(vp).exists():
            raise FileNotFoundError(f"Not found: {vp}")
        stem = Path(vp).stem
        ap = str(out / f"{stem}_annotated.mp4") if annotate else None
        r = detector.detect(vp, ap)
        r.to_dataframe().to_csv(out / f"{stem}_hits.csv", index=False)
        results.append(r)
        print(f"  DONE {r.video_name}: {len(r.hits)} hits | "
              f"racket={len(r.racket_candidates)} "
              f"swing={len(r.swing_candidates)} audio={len(r.audio_candidates)}")

    combined = pd.concat([r.to_dataframe() for r in results], ignore_index=True)
    if not combined.empty:
        combined["confidence"] = combined["confidence"].astype(float).clip(0.0, 1.0)
    combined.to_csv(out / "all_videos_hit_frames.csv", index=False)

    payload = [{"video_name": r.video_name, "fps": r.fps, "frame_count": r.frame_count,
                "num_hits": len(r.hits),
                "signal_counts": {"racket": len(r.racket_candidates),
                                  "swing": len(r.swing_candidates),
                                  "audio": len(r.audio_candidates)},
                "hits": [{"frame": h.frame, "timestamp_sec": round(h.timestamp_sec, 3),
                          "evidence": h.evidence, "confidence": round(_clip_prob(h.confidence), 4),
                          "nearest_racket_frame": h.nearest_racket_frame,
                          "nearest_swing_frame": h.nearest_swing_frame,
                          "nearest_audio_frame": h.nearest_audio_frame}
                         for h in r.hits]} for r in results]
    (out / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return results


def _default_videos() -> List[str]:
    return sorted(str(p) for p in (Path(__file__).parent / "videos").glob("*.mp4"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Tennis/racket-sport hit detector — racket velocity + pose + audio")
    p.add_argument("--videos", nargs="+", default=_default_videos())
    p.add_argument("--output-dir", default=str(Path(__file__).parent / "outputs"))
    p.add_argument("--annotate", action="store_true", default=True)
    p.add_argument("--no-annotate", dest="annotate", action="store_false")
    p.add_argument("--disable-pose", action="store_true")
    p.add_argument("--disable-audio", action="store_true")
    p.add_argument("--disable-racket", action="store_true")
    p.add_argument("--pose-model", default="yolov8n-pose.pt")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    print(f"\nProcessing {len(args.videos)} video(s) ...")
    results = run_batch(
        videos=args.videos, output_dir=args.output_dir,
        annotate=args.annotate,
        disable_pose=args.disable_pose,
        disable_audio=args.disable_audio,
        disable_racket=args.disable_racket,
        pose_model=args.pose_model,
    )
    total = sum(len(r.hits) for r in results)
    print(f"\n=== Total hits: {total} across {len(results)} videos ===")
    print(f"Outputs: {Path(args.output_dir).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
