"""Physically-based 3D raytraced video renderer for the 3D MuJoCo gantry.

Compiles `experiments/gantry/raytrace_gantry.cpp` on demand with `clang++ -O3`
into `build/raytrace_gantry`, computes detachable-ballast projectile and floor-bounce
trajectories from the MuJoCo state trace, and encodes web-ready H.264 (`yuv420p`,
`+faststart`) MP4 videos via `ffmpeg`.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Sequence

import numpy as np
from PIL import Image

from experiments.gantry.physics import SAFETY_SWING_DEG


ROOT = Path(__file__).resolve().parents[2]
CPP_SRC = Path(__file__).resolve().parent / "raytrace_gantry.cpp"
RAYTRACER_BIN = ROOT / "build/raytrace_gantry"


def ensure_raytracer() -> Path:
    """Compile the C++17 multi-threaded PBR raytracer if missing or out of date."""
    RAYTRACER_BIN.parent.mkdir(parents=True, exist_ok=True)
    if not RAYTRACER_BIN.exists() or RAYTRACER_BIN.stat().st_mtime < CPP_SRC.stat().st_mtime:
        clang = shutil.which("clang++") or "/usr/bin/clang++"
        subprocess.run(
            [
                clang,
                "-O3",
                "-std=c++17",
                "-ffast-math",
                "-pthread",
                str(CPP_SRC),
                "-o",
                str(RAYTRACER_BIN),
            ],
            check=True,
        )
    return RAYTRACER_BIN


def _compute_ballast_trajectory(
    trace: Sequence[dict[str, float]],
    shift_step: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute 3D trajectory and floor-impact ripple of the detachable ballast weight."""
    n = len(trace)
    dx = np.zeros(n, dtype=np.float64)
    dy = np.zeros(n, dtype=np.float64)
    dz = np.zeros(n, dtype=np.float64)
    ring = np.zeros(n, dtype=np.float64)
    if shift_step is None:
        return dx, dy, dz, ring

    pos = np.zeros(3, dtype=np.float64)
    vel = np.zeros(3, dtype=np.float64)
    impact_t = -1.0

    for i, r in enumerate(trace):
        cdir = np.array(
            [
                r["pay_x"] - r["cart_x"],
                r["pay_y"] - r["cart_y"],
                r["pay_z"] - (r["cart_z"] - 0.008),
            ],
            dtype=np.float64,
        )
        cdir /= max(1e-6, float(np.linalg.norm(cdir)))
        if i < shift_step:
            docked = np.array([r["pay_x"], r["pay_y"], r["pay_z"]], dtype=np.float64) + 0.078 * cdir
            dx[i], dy[i], dz[i] = docked[0], docked[1], docked[2]
        else:
            if i == shift_step:
                prev = trace[max(0, shift_step - 1)]
                pos = np.array([dx[shift_step - 1], dy[shift_step - 1], dz[shift_step - 1]], dtype=np.float64)
                raw_v = np.array(
                    [
                        r["pay_x"] - prev["pay_x"],
                        r["pay_y"] - prev["pay_y"],
                        r["pay_z"] - prev["pay_z"],
                    ],
                    dtype=np.float64,
                ) / 0.04
                # Damped horizontal release velocity so detached sub-payload lands inside workspace
                vel = np.array([0.38 * raw_v[0], 0.38 * raw_v[1], min(0.0, raw_v[2])], dtype=np.float64)
            for _ in range(10):
                dt_sub = 0.04 / 10.0
                vel[2] -= 9.81 * dt_sub
                pos += vel * dt_sub
                if pos[2] <= 0.038:
                    pos[2] = 0.038
                    if abs(vel[2]) > 0.35 and impact_t < 0.0:
                        impact_t = i * 0.04
                    vel[2] = -0.28 * vel[2] if abs(vel[2]) > 0.25 else 0.0
                    vel[0] *= 0.80
                    vel[1] *= 0.80
            dx[i], dy[i], dz[i] = pos[0], pos[1], pos[2]
            if impact_t >= 0.0:
                ring[i] = (i * 0.04 - impact_t) * 0.55

    return dx, dy, dz, ring


def raytrace_sequence(
    trace: Sequence[dict[str, float]],
    goal_xy: tuple[float, float],
    *,
    width: int = 960,
    height: int = 540,
    ss: int = 2,
    stride: int = 1,
    shift_step: int | None = None,
    accent_rgb: tuple[float, float, float] = (0.08, 0.38, 0.82),
    payload_rgb: tuple[float, float, float] = (0.96, 0.30, 0.04),
    cam_orbit_deg: float = 11.0,
) -> list[tuple[int, Image.Image]]:
    """Render a trace at (width x height) via the C++17 studio PBR raytracer."""
    bin_path = ensure_raytracer()
    n = len(trace)
    has_drop = 1 if shift_step is not None else 0
    dx, dy, dz, ring = _compute_ballast_trajectory(trace, shift_step)

    lines = [
        f"{width} {height} {ss} {goal_xy[0]:.5f} {goal_xy[1]:.5f} "
        f"{accent_rgb[0]:.4f} {accent_rgb[1]:.4f} {accent_rgb[2]:.4f} "
        f"{payload_rgb[0]:.4f} {payload_rgb[1]:.4f} {payload_rgb[2]:.4f} "
        f"{cam_orbit_deg:.2f} {n} {stride}"
    ]
    violated = 0
    for i, r in enumerate(trace):
        if float(r["swing_deg"]) > SAFETY_SWING_DEG:
            violated = 1
        released = int(shift_step is not None and i >= shift_step)
        lines.append(
            f"{r['cart_x']:.5f} {r['cart_y']:.5f} {r['cart_z']:.5f} "
            f"{r['pay_x']:.5f} {r['pay_y']:.5f} {r['pay_z']:.5f} "
            f"{r['tip_err']:.5f} {r['swing_deg']:.3f} {r['param_unc']:.4f} "
            f"{has_drop} {dx[i]:.5f} {dy[i]:.5f} {dz[i]:.5f} "
            f"{released} {ring[i]:.4f} {violated}"
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        spec_path = tmp / "spec.txt"
        rgb_path = tmp / "frames.rgb"
        spec_path.write_text("\n".join(lines) + "\n")
        subprocess.run([str(bin_path), str(spec_path), str(rgb_path)], check=True)
        raw = rgb_path.read_bytes()

    frame_bytes = width * height * 3
    indices = list(range(0, n, stride))
    out: list[tuple[int, Image.Image]] = []
    for k, step_idx in enumerate(indices):
        chunk = raw[k * frame_bytes : (k + 1) * frame_bytes]
        arr = np.frombuffer(chunk, dtype=np.uint8).reshape((height, width, 3))
        out.append((step_idx, Image.fromarray(arr, mode="RGB")))
    return out


def encode_mp4_pipe(frames: Sequence[Image.Image], output_mp4: Path, fps: int = 25, crf: int = 17) -> None:
    """Stream raw RGB24 frames directly into ffmpeg stdin."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg binary not found in PATH")
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    w, h = frames[0].size
    proc = subprocess.Popen(
        [
            ffmpeg,
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdin is not None
    for frame in frames:
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg encoding failed for {output_mp4} (exit code {rc})")


def render_single_clip(
    trace: Sequence[dict[str, float]],
    goal_xy: tuple[float, float],
    output_mp4: Path,
    *,
    width: int = 960,
    height: int = 540,
    ss: int = 2,
    stride: int = 2,
    fps: int = 25,
    crf: int = 17,
    shift_step: int | None = None,
    accent_rgb: tuple[float, float, float] = (0.08, 0.38, 0.82),
    payload_rgb: tuple[float, float, float] = (0.96, 0.30, 0.04),
    cam_orbit_deg: float = 11.0,
    poster_png: Path | None = None,
) -> list[Image.Image]:
    """Render one standalone 3D PBR MP4 clip (and optional poster image)."""
    raw_pairs = raytrace_sequence(
        trace,
        goal_xy,
        width=width,
        height=height,
        ss=ss,
        stride=stride,
        shift_step=shift_step,
        accent_rgb=accent_rgb,
        payload_rgb=payload_rgb,
        cam_orbit_deg=cam_orbit_deg,
    )
    frames = [img for _, img in raw_pairs]
    encode_mp4_pipe(frames, output_mp4, fps=fps, crf=crf)
    if poster_png is not None:
        poster_png.parent.mkdir(parents=True, exist_ok=True)
        frames[-1].save(poster_png)
    return frames


def render_three_way_triptych(
    clips: Sequence[tuple[Path, str, tuple[int, int, int]]],
    output_mp4: Path,
    fps: int = 25,
) -> None:
    """Compose 3 pure-3D studio MP4 clips horizontally via ffmpeg filter_complex for standalone viewing."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg binary not found in PATH")
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(clips[0][0]),
            "-i",
            str(clips[1][0]),
            "-i",
            str(clips[2][0]),
            "-filter_complex",
            "[0:v][1:v][2:v]hstack=inputs=3,scale=1500:-2[v]",
            "-map",
            "[v]",
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
