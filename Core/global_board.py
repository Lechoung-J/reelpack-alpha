"""Global frame overview board: default 1 FPS whole-video visual coverage.

This module produces auditable visual overview evidence independent of shot
detection and without visual-similarity deduplication. It never classifies
media, never sends overview frames to OCR, and never calls any vision model.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


OVERVIEW_VERSION = "1fps-v1"
DEFAULT_INTERVAL_SECONDS = 1.0
DEFAULT_PAGE_SIZE = 60
WHOLE_BOARD_MAX_FRAMES = 180
DEFAULT_MAX_FRAMES = 3600
DEFAULT_CHUNK_SECONDS = 300.0
DEFAULT_FRAMES = 16  # Retained as legacy symbol; default sampling is 1 FPS interval.
MIN_FRAMES = 1
MAX_FRAMES = DEFAULT_MAX_FRAMES

# Default per-page tile sizes (aspect-preserving via ImageOps.contain).
LANDSCAPE_TILE_WIDTH = 320
LANDSCAPE_TILE_HEIGHT = 180
PORTRAIT_TILE_WIDTH = 180
PORTRAIT_TILE_HEIGHT = 320
LABEL_HEIGHT = 18

# Compact tile sizes used only for whole-video contact sheet when 61..180 frames.
COMPACT_LANDSCAPE_TILE_WIDTH = 240
COMPACT_LANDSCAPE_TILE_HEIGHT = 135
COMPACT_PORTRAIT_TILE_WIDTH = 135
COMPACT_PORTRAIT_TILE_HEIGHT = 240
COMPACT_LABEL_HEIGHT = 18

TILE_WIDTH = LANDSCAPE_TILE_WIDTH
TILE_HEIGHT = LANDSCAPE_TILE_HEIGHT
BACKGROUND = "#151515"

_PTS_RE = re.compile(r"pts_time:([+-]?\d+(?:\.\d+)?)")
_PTS_N0_RE = re.compile(r"\bn:\s*0\b[^\n]*?\bpts_time:([+-]?\d+(?:\.\d+)?)")
_OVERVIEW_SUBDIR = Path("assets") / "overview"
_OVERVIEW_METADATA_NAME = "overview.json"
_OVERVIEW_BOARD_NAME = "overview-board.jpg"


def _failed(reason, *, media=None, out=None, sampling=None) -> dict[str, Any]:
    return {
        "status": "failed",
        "overview_version": OVERVIEW_VERSION,
        "reason": str(reason),
        "path": None,
        "whole_video_board": None,
        "whole_video_board_reason": None,
        "pages": [],
        "media": str(media) if media is not None else None,
        "out": str(out) if out is not None else None,
        "media_info": {},
        "sampling": sampling or {
            "mode": "interval",
            "interval_seconds": DEFAULT_INTERVAL_SECONDS,
            "requested_frames": None,
            "independent_of_shots": True,
            "visual_deduplication": False,
        },
        "counts": {
            "planned": 0,
            "decoded_unique": 0,
            "mapped": 0,
            "reused_source_frames": 0,
            "missing": 0,
            "failed": 0,
            "packaged": 0,
            "in_boards": 0,
        },
        "completed_range": None,
        "gaps": [],
        "frames": [],
        "grid": {},
    }


def _parse_ratio(value: Any) -> float | None:
    if not isinstance(value, str) or "/" not in value:
        try:
            num = float(value)
            return num if math.isfinite(num) and num > 0 else None
        except (TypeError, ValueError):
            return None
    left, right = value.split("/", 1)
    try:
        num, den = float(left), float(right)
    except ValueError:
        return None
    if den == 0 or not math.isfinite(num / den) or num / den <= 0:
        return None
    return num / den


def _extract_rotation(stream: dict[str, Any]) -> int:
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(round(float(tags["rotate"]))) % 360
        except (TypeError, ValueError):
            pass
    for side in stream.get("side_data_list") or []:
        if isinstance(side, dict) and side.get("rotation") is not None:
            try:
                return int(round(float(side["rotation"]))) % 360
            except (TypeError, ValueError):
                continue
    return 0


def probe_media_info(media_path: Path) -> dict[str, Any]:
    """Probe duration, dimensions, display rotation and frame-rate hints."""
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=index,codec_type,codec_name,width,height,avg_frame_rate,r_frame_rate,duration:stream_tags=rotate:stream_side_data=rotation",
            "-of",
            "json",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or "").strip() or f"ffprobe exited {completed.returncode}"
        raise RuntimeError(f"无法读取媒体信息: {detail}")
    try:
        payload = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe 输出无法解析: {exc}") from exc

    streams = [s for s in payload.get("streams") or [] if isinstance(s, dict)]
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise RuntimeError("媒体文件不含可用视频流")

    duration = None
    for raw_dur in ((payload.get("format") or {}).get("duration"), video.get("duration")):
        if raw_dur is None:
            continue
        try:
            candidate = float(raw_dur)
            if math.isfinite(candidate) and candidate > 0:
                duration = candidate
                break
        except (TypeError, ValueError):
            continue
    if duration is None:
        raise RuntimeError("媒体时长无效或缺失")

    width = int(video.get("width") or 0) or None
    height = int(video.get("height") or 0) or None
    rotation = _extract_rotation(video)
    if width and height and rotation in (90, 270):
        display_width, display_height = height, width
    else:
        display_width, display_height = width, height

    avg_fps = _parse_ratio(video.get("avg_frame_rate"))
    r_fps = _parse_ratio(video.get("r_frame_rate"))
    vfr_suspected = bool(
        avg_fps and r_fps and abs(avg_fps - r_fps) / max(avg_fps, r_fps) > 0.05
    )

    return {
        "duration_seconds": duration,
        "width": width,
        "height": height,
        "display_width": display_width,
        "display_height": display_height,
        "rotation": rotation,
        "codec": video.get("codec_name"),
        "avg_fps": round(avg_fps, 4) if avg_fps is not None else None,
        "r_fps": round(r_fps, 4) if r_fps is not None else None,
        "vfr_suspected": vfr_suspected,
    }


def _probe_duration(media_path: Path) -> float:
    return float(probe_media_info(media_path)["duration_seconds"])


def plan_interval_timestamps(duration: float, interval: float = DEFAULT_INTERVAL_SECONDS) -> list[float]:
    """Plan t = 0, s, 2s, ... with t < duration (epsilon-guarded for mux rounding)."""
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"媒体时长无效: {duration!r}")
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError(f"采样间隔无效: {interval!r}")
    count = max(1, math.floor((duration - 1e-6) / interval) + 1)
    return [round(index * interval, 6) for index in range(count)]


def _even_timestamps(duration: float, count: int) -> list[float]:
    """Midpoint sampling for explicit --frames N compatibility."""
    return [round(duration * (index + 0.5) / count, 6) for index in range(count)]


def _load_font(size: int = 12):
    from PIL import ImageFont
    for name in ("DejaVuSans.ttf", "Arial.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 has no size argument
        return ImageFont.load_default()


def _format_mmss(seconds: float) -> str:
    total = max(0.0, float(seconds))
    mins, secs = divmod(int(total), 60)
    if mins >= 60:
        hours, mins = divmod(mins, 60)
        return f"{hours:d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _tile_label(entry: dict[str, Any]) -> str:
    idx = entry["index"] + 1
    planned = entry["planned_timestamp"]
    actual = entry.get("actual_timestamp")
    if actual is None:
        return f"#{idx:03d} {_format_mmss(planned)} ({entry.get('status', 'gap')})"
    reused = bool(entry.get("reused_source_frame"))
    if reused or abs(actual - planned) > 0.05:
        return f"#{idx:03d} @{planned:.1f}s src:{actual:.2f}s"
    return f"#{idx:03d} {_format_mmss(planned)} ({actual:.2f}s)"


def _extract_single_frame_with_pts(
    media_path: Path, timestamp: float, destination: Path, *, max_dim: int = 480
) -> tuple[bool, float | None, str | None]:
    """Decode one frame at timestamp and capture real decoded pts_time via showinfo."""
    scale_expr = f"scale='if(gte(iw,ih),min(iw,{max_dim}),-2)':'if(gte(iw,ih),-2,min(ih,{max_dim}))'"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-v",
        "info",
        "-ss",
        f"{max(0.0, timestamp):.6f}",
        "-i",
        str(media_path),
        "-copyts",
        "-frames:v",
        "1",
        "-vf",
        f"{scale_expr},showinfo",
        "-q:v",
        "3",
        "-y",
        str(destination),
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if completed.returncode != 0 or not destination.is_file() or destination.stat().st_size == 0:
        destination.unlink(missing_ok=True)
        detail = (completed.stderr or "").strip().splitlines()[-1:] or [f"ffmpeg exited {completed.returncode}"]
        return False, None, detail[0]
    n0_match = _PTS_N0_RE.search(completed.stderr or "")
    if n0_match:
        actual_pts = float(n0_match.group(1))
    else:
        pts_matches = _PTS_RE.findall(completed.stderr or "")
        actual_pts = float(pts_matches[0]) if pts_matches else None
    return True, actual_pts, None


def _extract_chunk_interval(
    media_path: Path,
    chunk_start: float,
    chunk_end: float,
    interval: float,
    dest_dir: Path,
    *,
    use_seek: bool,
    stop_at_end: bool = False,
    max_dim: int = 480,
) -> tuple[list[tuple[float, Path]], str | None]:
    """Stream-decode bucket-first frames in [chunk_start, chunk_end) with true PTS."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    interval_expr = f"{interval:.9f}"
    scale_expr = f"scale='if(gte(iw,ih),min(iw,{max_dim}),-2)':'if(gte(iw,ih),-2,min(ih,{max_dim}))'"
    select_expr = (
        f"select='eq(n,0)+gt(floor((t+0.0005)/{interval_expr}),"
        f"floor((prev_selected_t+0.0005)/{interval_expr}))'"
    )
    vf = f"{select_expr},{scale_expr},showinfo"
    pattern = str(dest_dir / "src_%06d.jpg")

    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-v", "info"]
    if use_seek:
        cmd += ["-ss", f"{max(0.0, chunk_start):.6f}", "-to", f"{chunk_end:.6f}"]
    elif stop_at_end:
        cmd += ["-to", f"{chunk_end:.6f}"]
    cmd += [
        "-i",
        str(media_path),
    ]
    if use_seek:
        cmd += ["-copyts"]
    cmd += [
        "-vf",
        vf,
        "-fps_mode",
        "passthrough",
        "-q:v",
        "3",
        "-y",
        pattern,
    ]

    try:
        completed = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return [], f"分块 [{chunk_start:.1f}s, {chunk_end:.1f}s) 解码超时"

    files = sorted(dest_dir.glob("src_*.jpg"))
    pts_list = [float(val) for val in _PTS_RE.findall(completed.stderr or "")]

    if completed.returncode != 0 and not files:
        lines = [line.strip() for line in (completed.stderr or "").splitlines() if line.strip()]
        tail = lines[-1] if lines else f"ffmpeg exited {completed.returncode}"
        return [], f"分块 [{chunk_start:.1f}s, {chunk_end:.1f}s) 解码失败: {tail}"

    if len(files) != len(pts_list):
        # Keep paired prefix only; never fabricate PTS for unpaired files.
        pair_count = min(len(files), len(pts_list))
        files = files[:pair_count]
        pts_list = pts_list[:pair_count]

    decoded = [
        (pts, path)
        for pts, path in zip(pts_list, files)
        if path.is_file() and path.stat().st_size > 0 and math.isfinite(pts)
    ]
    decoded.sort(key=lambda item: item[0])
    error = None
    if completed.returncode != 0:
        lines = [line.strip() for line in (completed.stderr or "").splitlines() if line.strip()]
        error = lines[-1] if lines else f"ffmpeg exited {completed.returncode}"
    return decoded, error


def _map_planned_interval_frames(
    planned_timestamps: list[float],
    interval: float,
    decoded_sources: list[tuple[float, Path]],
    failed_ranges: list[tuple[float, float, str]],
) -> list[dict[str, Any]]:
    """Map planned interval timestamps to real decoded source frames without fabricating PTS."""
    entries: list[dict[str, Any]] = []
    # Pre-index source frames by their real PTS order.
    sources = [(idx, pts, path) for idx, (pts, path) in enumerate(decoded_sources)]

    def failure_reason(ts: float) -> str | None:
        for lo, hi, reason in failed_ranges:
            if lo - 1e-6 <= ts < hi + 1e-6:
                return reason
        return None

    for index, planned in enumerate(planned_timestamps):
        lo = planned - 1e-3
        hi = planned + interval - 1e-3
        # 1. Prefer earliest decoded frame inside bucket [planned, planned + interval).
        in_bucket = next((src for src in sources if lo <= src[1] < hi), None)
        if in_bucket is not None:
            src_idx, pts, path = in_bucket
            entries.append({
                "index": index,
                "planned_timestamp": round(planned, 3),
                "actual_timestamp": round(pts, 3),
                "timestamp": round(pts, 3),
                "status": "decoded",
                "reused_source_frame": False,
                "source_frame_index": src_idx,
                "_image_path": path,
                "reason": None,
            })
            continue

        # 2. If this planned timestamp fell in a failed chunk and has no frame in bucket, report failed.
        fail_msg = failure_reason(planned)
        if fail_msg is not None:
            entries.append({
                "index": index,
                "planned_timestamp": round(planned, 3),
                "actual_timestamp": None,
                "timestamp": round(planned, 3),
                "status": "failed",
                "reused_source_frame": False,
                "source_frame_index": None,
                "_image_path": None,
                "reason": fail_msg,
            })
            continue

        # 3. Low-FPS or VFR pause: map to latest decoded frame held on screen (pts < planned).
        prior = None
        for src in sources:
            if src[1] < lo:
                prior = src
            else:
                break
        if prior is not None:
            src_idx, pts, path = prior
            entries.append({
                "index": index,
                "planned_timestamp": round(planned, 3),
                "actual_timestamp": round(pts, 3),
                "timestamp": round(pts, 3),
                "status": "reused_source",
                "reused_source_frame": True,
                "source_frame_index": src_idx,
                "_image_path": path,
                "reason": "source_frame_held_across_interval",
            })
            continue

        # 4. No frame at or before planned time (e.g., delayed first frame or decode gap).
        entries.append({
            "index": index,
            "planned_timestamp": round(planned, 3),
            "actual_timestamp": None,
            "timestamp": round(planned, 3),
            "status": "missing",
            "reused_source_frame": False,
            "source_frame_index": None,
            "_image_path": None,
            "reason": "no_decoded_frame_at_or_before_target",
        })

    return entries


def _choose_grid_and_tiles(
    count: int,
    *,
    is_portrait: bool,
    compact: bool = False,
    explicit_cols: int | None = None,
) -> tuple[int, int, int, int, int]:
    if compact:
        tile_w = COMPACT_PORTRAIT_TILE_WIDTH if is_portrait else COMPACT_LANDSCAPE_TILE_WIDTH
        tile_h = COMPACT_PORTRAIT_TILE_HEIGHT if is_portrait else COMPACT_LANDSCAPE_TILE_HEIGHT
        label_h = COMPACT_LABEL_HEIGHT
        default_cols = 12 if is_portrait else 10
    else:
        tile_w = PORTRAIT_TILE_WIDTH if is_portrait else LANDSCAPE_TILE_WIDTH
        tile_h = PORTRAIT_TILE_HEIGHT if is_portrait else LANDSCAPE_TILE_HEIGHT
        label_h = LABEL_HEIGHT
        if count <= 16:
            default_cols = 4
        elif is_portrait:
            default_cols = 10
        else:
            default_cols = 6

    cols = explicit_cols if explicit_cols is not None else default_cols
    cols = max(1, min(int(cols), max(1, count)))
    rows = max(1, math.ceil(count / cols))
    return cols, rows, tile_w, tile_h, label_h


def _render_board_image(
    entries: list[dict[str, Any]],
    destination: Path,
    *,
    is_portrait: bool,
    compact: bool = False,
    explicit_cols: int | None = None,
    page_index: int | None = None,
) -> dict[str, Any]:
    from PIL import Image, ImageDraw, ImageOps

    count = len(entries)
    cols, rows, tile_w, tile_h, label_h = _choose_grid_and_tiles(
        count, is_portrait=is_portrait, compact=compact, explicit_cols=explicit_cols
    )
    cell_h = tile_h + label_h
    board = Image.new("RGB", (cols * tile_w, rows * cell_h), BACKGROUND)
    draw = ImageDraw.Draw(board)
    font = _load_font(11 if compact else 12)

    # Cache resized tiles per unique source image path to avoid re-decoding held frames.
    tile_cache: dict[Path, Any] = {}
    in_board_count = 0

    for tile_idx, entry in enumerate(entries):
        x = (tile_idx % cols) * tile_w
        y = (tile_idx // cols) * cell_h
        img_path = entry.get("_image_path")
        if img_path is not None and Path(img_path).is_file():
            key = Path(img_path)
            tile = tile_cache.get(key)
            if tile is None:
                with Image.open(key) as raw:
                    tile = ImageOps.contain(raw.convert("RGB"), (tile_w, tile_h))
                tile_cache[key] = tile
            board.paste(tile, (x + (tile_w - tile.width) // 2, y + (tile_h - tile.height) // 2))
            in_board_count += 1
        else:
            # Explicit placeholder for missing/failed frame: never silently skipped.
            draw.rectangle([x + 2, y + 2, x + tile_w - 3, y + tile_h - 3], outline="#666666", fill="#252525")
            draw.text((x + 8, y + tile_h // 2 - 6), f"MISSING: {entry.get('status', 'gap')}", fill="#ff8888", font=font)

        label = _tile_label(entry)
        draw.text((x + 5, y + tile_h + 3), label, fill="white", font=font)
        if page_index is not None:
            entry["page_index"] = page_index
            entry["tile_index"] = tile_idx

    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".jpg", dir=str(destination.parent))
    os.close(fd)
    try:
        board.save(temporary_name, format="JPEG", quality=88 if compact else 90)
        os.replace(temporary_name, destination)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise

    return {
        "cols": cols,
        "rows": rows,
        "count": count,
        "rendered_tiles": in_board_count,
        "tile_width": tile_w,
        "tile_height": tile_h,
        "label_height": label_h,
        "frame_width": cols * tile_w,
        "frame_height": rows * cell_h,
    }


def _page_path_for(base_out: Path, page_index: int) -> Path:
    stem = base_out.stem
    suffix = base_out.suffix or ".jpg"
    return base_out.parent / f"{stem}_p{page_index:03d}{suffix}"


def _atomic_json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass


def build_global_board(
    media_path,
    out_path,
    *,
    interval: float | None = None,
    frames: int | None = None,
    grid_cols: int | None = None,
    page_size: int = DEFAULT_PAGE_SIZE,
    max_frames: int = DEFAULT_MAX_FRAMES,
    chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
) -> dict[str, Any]:
    """Build default 1 FPS (or explicit interval/fixed-count) whole-video overview boards.

    Never raises: any decode, dependency or filesystem failure is returned as
    ``status == "failed"`` (or ``"partial"`` when some chunks succeeded) with
    auditable counts, gaps, and explicit planned vs. decoded timestamps.
    """
    try:
        media = Path(media_path).expanduser()
        out = Path(out_path).expanduser().resolve()
    except Exception as exc:
        return _failed(exc, media=media_path, out=out_path)

    if interval is not None and frames is not None:
        return _failed("interval 与 frames 不能同时指定", media=media, out=out)

    mode = "fixed_count" if frames is not None else "interval"
    eff_interval: float | None = None
    eff_requested_frames: int | None = None

    try:
        if mode == "interval":
            eff_interval = DEFAULT_INTERVAL_SECONDS if interval is None else float(interval)
            if not math.isfinite(eff_interval) or eff_interval <= 0:
                return _failed(f"采样间隔必须为正有限数: {interval!r}", media=media, out=out)
        else:
            eff_requested_frames = int(frames)
            if eff_requested_frames < 1:
                return _failed(f"帧数必须为正整数: {frames!r}", media=media, out=out)
        page_size = int(page_size)
        max_frames = int(max_frames)
        chunk_seconds = float(chunk_seconds)
        if page_size < 1 or max_frames < 1 or not math.isfinite(chunk_seconds) or chunk_seconds <= 0:
            return _failed("分页大小、帧预算或分块时长无效", media=media, out=out)
        if grid_cols is not None:
            grid_cols = int(grid_cols)
            if grid_cols < 1:
                return _failed(f"列数必须为正整数: {grid_cols!r}", media=media, out=out)
    except (TypeError, ValueError) as exc:
        return _failed(f"采样参数无效: {exc}", media=media, out=out)

    sampling_meta: dict[str, Any] = {
        "mode": mode,
        "interval_seconds": eff_interval,
        "requested_frames": eff_requested_frames,
        "independent_of_shots": True,
        "visual_deduplication": False,
        "page_size": page_size,
        "max_frames_budget": max_frames,
        "chunk_seconds": chunk_seconds,
    }

    try:
        if not media.is_file():
            return _failed("媒体文件不存在或不是普通文件", media=media, out=out, sampling=sampling_meta)

        try:
            from PIL import Image  # noqa: F401
        except ImportError as exc:
            return _failed(f"帧板需要 Pillow: {exc}", media=media, out=out, sampling=sampling_meta)

        media_info = probe_media_info(media)
        duration = float(media_info["duration_seconds"])

        if mode == "interval":
            assert eff_interval is not None
            full_planned = plan_interval_timestamps(duration, eff_interval)
        else:
            assert eff_requested_frames is not None
            full_planned = _even_timestamps(duration, eff_requested_frames)

        budget_truncated = False
        if len(full_planned) > max_frames:
            budget_truncated = True
            planned_to_process = full_planned[:max_frames]
            unprocessed_planned = full_planned[max_frames:]
        else:
            planned_to_process = full_planned
            unprocessed_planned = []

        out.parent.mkdir(parents=True, exist_ok=True)
        entries: list[dict[str, Any]] = []
        decoded_unique = 0
        chunk_errors: list[tuple[float, float, str]] = []

        with tempfile.TemporaryDirectory(prefix=".frame-board-", dir=str(out.parent)) as temp:
            temp_dir = Path(temp)
            if mode == "interval":
                assert eff_interval is not None
                # Stream-extract in bounded chunks so long videos stay bounded in memory & disk.
                all_decoded: list[tuple[float, Path]] = []
                process_end = min(duration, (planned_to_process[-1] + eff_interval) if planned_to_process else duration)
                use_chunking = process_end > chunk_seconds * 1.15
                if not use_chunking:
                    chunk_decoded, err = _extract_chunk_interval(
                        media,
                        0.0,
                        process_end,
                        eff_interval,
                        temp_dir / "chunk_0000",
                        use_seek=False,
                        stop_at_end=(budget_truncated or process_end < duration - 1e-3),
                    )
                    all_decoded.extend(chunk_decoded)
                    if err and not chunk_decoded:
                        chunk_errors.append((0.0, process_end, err))
                else:
                    chunk_idx = 0
                    cursor = 0.0
                    while cursor < process_end - 1e-6:
                        chunk_hi = min(process_end, cursor + chunk_seconds)
                        chunk_decoded, err = _extract_chunk_interval(
                            media,
                            cursor,
                            chunk_hi,
                            eff_interval,
                            temp_dir / f"chunk_{chunk_idx:04d}",
                            use_seek=(chunk_idx > 0 or chunk_hi < duration),
                        )
                        all_decoded.extend(chunk_decoded)
                        if err and not chunk_decoded:
                            chunk_errors.append((cursor, chunk_hi, err))
                        cursor = chunk_hi
                        chunk_idx += 1

                # Deduplicate overlapping chunk boundary frames by PTS (keep earliest file).
                deduped_sources: list[tuple[float, Path]] = []
                all_decoded.sort(key=lambda item: item[0])
                for pts, path in all_decoded:
                    if deduped_sources and abs(pts - deduped_sources[-1][0]) < 1e-4:
                        continue
                    deduped_sources.append((pts, path))
                decoded_unique = len(deduped_sources)
                entries = _map_planned_interval_frames(
                    planned_to_process, eff_interval, deduped_sources, chunk_errors
                )
            else:
                # Explicit --frames N midpoint sampling with real PTS capture.
                seen_pts: set[float] = set()
                for index, planned in enumerate(planned_to_process):
                    dest = temp_dir / f"frame_{index:05d}.jpg"
                    ok, actual_pts, err = _extract_single_frame_with_pts(media, planned, dest)
                    if ok:
                        pts_val = round(actual_pts, 3) if actual_pts is not None else None
                        if pts_val is not None:
                            seen_pts.add(pts_val)
                        else:
                            decoded_unique += 1
                        entries.append({
                            "index": index,
                            "planned_timestamp": round(planned, 3),
                            "actual_timestamp": pts_val,
                            "timestamp": pts_val if pts_val is not None else round(planned, 3),
                            "status": "decoded",
                            "reused_source_frame": False,
                            "source_frame_index": index,
                            "_image_path": dest,
                            "reason": None,
                        })
                    else:
                        entries.append({
                            "index": index,
                            "planned_timestamp": round(planned, 3),
                            "actual_timestamp": None,
                            "timestamp": round(planned, 3),
                            "status": "failed",
                            "reused_source_frame": False,
                            "source_frame_index": None,
                            "_image_path": None,
                            "reason": err or "decode_failed",
                        })
                decoded_unique += len(seen_pts)

            # Append any budget-truncated planned timestamps as explicit unprocessed gaps.
            base_idx = len(entries)
            for offset, planned in enumerate(unprocessed_planned):
                entries.append({
                    "index": base_idx + offset,
                    "planned_timestamp": round(planned, 3),
                    "actual_timestamp": None,
                    "timestamp": round(planned, 3),
                    "status": "failed",
                    "reused_source_frame": False,
                    "source_frame_index": None,
                    "_image_path": None,
                    "reason": f"exceeded_max_frames_budget({max_frames})",
                })

            mapped_entries = [e for e in entries if e["_image_path"] is not None]
            if not mapped_entries:
                first_reason = next((e["reason"] for e in entries if e.get("reason")), "无法解码任何视频帧")
                return _failed(first_reason, media=media, out=out, sampling=sampling_meta)

            # Detect actual orientation from first decoded image (post-autorotate).
            with Image.open(mapped_entries[0]["_image_path"]) as sample_img:
                actual_w, actual_h = sample_img.size
            is_portrait = actual_h > actual_w
            media_info["decoded_sample_width"] = actual_w
            media_info["decoded_sample_height"] = actual_h
            media_info["orientation"] = "portrait" if is_portrait else "landscape"

            # Render boards:
            # - <= page_size: single board at `out`, also pages[0] (no duplicate file).
            # - page_size < N <= WHOLE_BOARD_MAX_FRAMES: render both whole-video board at `out`
            #   AND high-res pages at `*_p001.jpg`, `*_p002.jpg`, ...
            # - N > WHOLE_BOARD_MAX_FRAMES: render all pages at `*_p001.jpg`... (no frame drop);
            #   primary `path` points to page 1, `whole_video_board` is None with reason.
            total_frames = len(entries)
            page_slices = [entries[i : i + page_size] for i in range(0, total_frames, page_size)]
            page_count = len(page_slices)
            pages_meta: list[dict[str, Any]] = []
            whole_video_board_meta: dict[str, Any] | None = None
            whole_video_board_reason: str | None = None

            if page_count == 1:
                grid = _render_board_image(
                    page_slices[0],
                    out,
                    is_portrait=is_portrait,
                    compact=False,
                    explicit_cols=grid_cols,
                    page_index=1,
                )
                actual_times = [e["actual_timestamp"] for e in page_slices[0] if e["actual_timestamp"] is not None]
                page_record = {
                    "page_index": 1,
                    "page_count": 1,
                    "path": str(out),
                    "frame_index_start": page_slices[0][0]["index"],
                    "frame_index_end": page_slices[0][-1]["index"],
                    "frame_count": len(page_slices[0]),
                    "planned_start_seconds": page_slices[0][0]["planned_timestamp"],
                    "planned_end_seconds": page_slices[0][-1]["planned_timestamp"],
                    "actual_start_seconds": min(actual_times) if actual_times else None,
                    "actual_end_seconds": max(actual_times) if actual_times else None,
                    "grid": grid,
                }
                pages_meta.append(page_record)
                whole_video_board_meta = {"path": str(out), "frame_count": total_frames, "grid": grid}
                primary_path = str(out)
                primary_grid = grid
            else:
                for p_idx, chunk in enumerate(page_slices, start=1):
                    page_dest = _page_path_for(out, p_idx)
                    p_grid = _render_board_image(
                        chunk,
                        page_dest,
                        is_portrait=is_portrait,
                        compact=False,
                        explicit_cols=grid_cols,
                        page_index=p_idx,
                    )
                    actual_times = [e["actual_timestamp"] for e in chunk if e["actual_timestamp"] is not None]
                    pages_meta.append({
                        "page_index": p_idx,
                        "page_count": page_count,
                        "path": str(page_dest),
                        "frame_index_start": chunk[0]["index"],
                        "frame_index_end": chunk[-1]["index"],
                        "frame_count": len(chunk),
                        "planned_start_seconds": chunk[0]["planned_timestamp"],
                        "planned_end_seconds": chunk[-1]["planned_timestamp"],
                        "actual_start_seconds": min(actual_times) if actual_times else None,
                        "actual_end_seconds": max(actual_times) if actual_times else None,
                        "grid": p_grid,
                    })

                if total_frames <= WHOLE_BOARD_MAX_FRAMES:
                    whole_grid = _render_board_image(
                        entries,
                        out,
                        is_portrait=is_portrait,
                        compact=True,
                        explicit_cols=grid_cols,
                        page_index=None,
                    )
                    whole_video_board_meta = {"path": str(out), "frame_count": total_frames, "grid": whole_grid}
                    primary_path = str(out)
                    primary_grid = whole_grid
                else:
                    whole_video_board_meta = None
                    whole_video_board_reason = (
                        f"采样总数 {total_frames} 超过单图拼板上限（{WHOLE_BOARD_MAX_FRAMES} 帧）；"
                        f"已完整分页为 {page_count} 页，未缩减采样总数。"
                    )
                    primary_path = pages_meta[0]["path"]
                    primary_grid = pages_meta[0]["grid"]

        # Strip internal temp paths before returning.
        clean_frames: list[dict[str, Any]] = []
        gaps: list[dict[str, Any]] = []
        reused_count = 0
        missing_count = 0
        failed_count = 0
        for entry in entries:
            item = {k: v for k, v in entry.items() if k != "_image_path"}
            clean_frames.append(item)
            if item["status"] == "reused_source":
                reused_count += 1
            elif item["status"] == "missing":
                missing_count += 1
                gaps.append({
                    "index": item["index"],
                    "planned_timestamp": item["planned_timestamp"],
                    "status": "missing",
                    "reason": item["reason"],
                })
            elif item["status"] == "failed":
                failed_count += 1
                gaps.append({
                    "index": item["index"],
                    "planned_timestamp": item["planned_timestamp"],
                    "status": "failed",
                    "reason": item["reason"],
                })

        mapped_count = len(clean_frames) - missing_count - failed_count
        completed_planned = [e["planned_timestamp"] for e in clean_frames if e["status"] in ("decoded", "reused_source")]
        completed_range = [min(completed_planned), max(completed_planned)] if completed_planned else None

        is_partial = bool(gaps) or budget_truncated or bool(chunk_errors)
        overall_status = "partial" if is_partial else "complete"
        overall_reason = None
        if is_partial:
            reasons = []
            if budget_truncated:
                reasons.append(f"命中帧预算上限 {max_frames}（计划 {len(full_planned)} 帧）")
            if chunk_errors:
                reasons.append(f"{len(chunk_errors)} 个分块解码失败")
            if missing_count:
                reasons.append(f"{missing_count} 个采样点缺少可用帧")
            if failed_count and not budget_truncated and not chunk_errors:
                reasons.append(f"{failed_count} 个采样点解码失败")
            overall_reason = "；".join(reasons) if reasons else "部分帧未能解码"

        return {
            "status": overall_status,
            "reason": overall_reason,
            "overview_version": OVERVIEW_VERSION,
            "path": primary_path,
            "whole_video_board": whole_video_board_meta,
            "whole_video_board_reason": whole_video_board_reason,
            "pages": pages_meta,
            "duration_seconds": round(duration, 3),
            "media_info": media_info,
            "sampling": sampling_meta,
            "counts": {
                "planned": len(full_planned),
                "decoded_unique": decoded_unique,
                "mapped": mapped_count,
                "reused_source_frames": reused_count,
                "missing": missing_count,
                "failed": failed_count,
                "packaged": mapped_count,
                "in_boards": sum(p["grid"]["rendered_tiles"] for p in pages_meta),
            },
            "completed_range": completed_range,
            "gaps": gaps,
            "frames": clean_frames,
            "grid": primary_grid,
        }
    except Exception as exc:  # engine contract: surface failure, never raise
        return _failed(exc, media=locals().get("media"), out=locals().get("out"), sampling=sampling_meta)


def _portable_overview_payload(board: dict[str, Any], package_dir: Path) -> dict[str, Any]:
    """Convert absolute paths in a build_global_board result to package-relative paths."""
    pkg = Path(package_dir).resolve()

    def rel(path_str: str | None) -> str | None:
        if not path_str:
            return None
        try:
            return str(Path(path_str).resolve().relative_to(pkg))
        except ValueError:
            return path_str

    pages = []
    for page in board.get("pages") or []:
        p = dict(page)
        p["relative_path"] = rel(p.get("path"))
        p.pop("path", None)
        pages.append(p)

    whole = board.get("whole_video_board")
    whole_rel = None
    if isinstance(whole, dict):
        whole_rel = {
            "relative_path": rel(whole.get("path")),
            "frame_count": whole.get("frame_count"),
            "grid": whole.get("grid"),
        }

    return {
        "status": board.get("status", "failed"),
        "reason": board.get("reason"),
        "overview_version": board.get("overview_version", OVERVIEW_VERSION),
        "metadata_relative_path": str(_OVERVIEW_SUBDIR / _OVERVIEW_METADATA_NAME),
        "primary_relative_path": rel(board.get("path")),
        "whole_video_board": whole_rel,
        "whole_video_board_reason": board.get("whole_video_board_reason"),
        "duration_seconds": board.get("duration_seconds"),
        "media_info": board.get("media_info") or {},
        "sampling": board.get("sampling") or {},
        "counts": board.get("counts") or {},
        "completed_range": board.get("completed_range"),
        "gaps": board.get("gaps") or [],
        "pages": pages,
        "grid": board.get("grid") or {},
    }


def resolve_overview_paths(overview: dict[str, Any] | None, package_dir: str | Path) -> dict[str, Any] | None:
    """Attach resolved absolute paths at runtime without mutating persisted JSON."""
    if not isinstance(overview, dict):
        return None
    pkg = Path(package_dir).expanduser().resolve()
    out = dict(overview)
    rel_meta = out.get("metadata_relative_path")
    if rel_meta:
        out["metadata_path"] = str((pkg / rel_meta).resolve())
    rel_primary = out.get("primary_relative_path")
    if rel_primary:
        out["primary_path"] = str((pkg / rel_primary).resolve())
    whole = out.get("whole_video_board")
    if isinstance(whole, dict) and whole.get("relative_path"):
        out["whole_video_board"] = {**whole, "path": str((pkg / whole["relative_path"]).resolve())}
    resolved_pages = []
    for page in out.get("pages") or []:
        if isinstance(page, dict) and page.get("relative_path"):
            resolved_pages.append({**page, "path": str((pkg / page["relative_path"]).resolve())})
    out["pages"] = resolved_pages
    return out


def build_package_overview(
    media_path: str | Path,
    package_dir: str | Path,
    *,
    interval: float = DEFAULT_INTERVAL_SECONDS,
    page_size: int = DEFAULT_PAGE_SIZE,
) -> dict[str, Any]:
    """Build default 1 FPS overview into ``package_dir/assets/overview`` atomically.

    Returns the portable overview summary dict (suitable for analysis.json and
    overview.json). Detailed per-frame rows are stored in overview.json so
    analysis.json stays compact while remaining 100% auditable.
    """
    pkg = Path(package_dir).expanduser().resolve()
    assets_dir = pkg / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    target_dir = pkg / _OVERVIEW_SUBDIR

    stage_dir = Path(tempfile.mkdtemp(prefix=".overview-stage-", dir=str(assets_dir)))
    try:
        board = build_global_board(
            media_path,
            stage_dir / _OVERVIEW_BOARD_NAME,
            interval=interval,
            page_size=page_size,
        )
        if board.get("status") not in ("complete", "partial"):
            shutil.rmtree(stage_dir, ignore_errors=True)
            return _portable_overview_payload(board, pkg)

        # Build metadata relative to final target_dir inside package_dir.
        def final_rel(staged_path: str | None) -> str | None:
            if not staged_path:
                return None
            name = Path(staged_path).name
            return str(_OVERVIEW_SUBDIR / name)

        portable_pages = []
        for page in board.get("pages") or []:
            p = dict(page)
            p["relative_path"] = final_rel(p.get("path"))
            p.pop("path", None)
            portable_pages.append(p)

        whole = board.get("whole_video_board")
        whole_rel = None
        if isinstance(whole, dict):
            whole_rel = {
                "relative_path": final_rel(whole.get("path")),
                "frame_count": whole.get("frame_count"),
                "grid": whole.get("grid"),
            }

        summary = {
            "status": board["status"],
            "reason": board.get("reason"),
            "overview_version": board.get("overview_version", OVERVIEW_VERSION),
            "metadata_relative_path": str(_OVERVIEW_SUBDIR / _OVERVIEW_METADATA_NAME),
            "primary_relative_path": final_rel(board.get("path")),
            "whole_video_board": whole_rel,
            "whole_video_board_reason": board.get("whole_video_board_reason"),
            "duration_seconds": board.get("duration_seconds"),
            "media_info": board.get("media_info") or {},
            "sampling": board.get("sampling") or {},
            "counts": board.get("counts") or {},
            "completed_range": board.get("completed_range"),
            "gaps": board.get("gaps") or [],
            "pages": portable_pages,
            "grid": board.get("grid") or {},
        }
        full_metadata = {**summary, "frames": board.get("frames") or []}
        _atomic_json_write(stage_dir / _OVERVIEW_METADATA_NAME, full_metadata)

        # Publish staged overview directory into package_dir/assets/overview.
        backup_dir: Path | None = None
        if target_dir.exists():
            backup_dir = Path(tempfile.mkdtemp(prefix=".overview-old-", dir=str(assets_dir)))
            shutil.rmtree(backup_dir)
            os.replace(target_dir, backup_dir)
        try:
            os.replace(stage_dir, target_dir)
        except Exception:
            if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
                os.replace(backup_dir, target_dir)
            raise
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        return summary
    except Exception as exc:
        shutil.rmtree(stage_dir, ignore_errors=True)
        return _portable_overview_payload(_failed(exc, media=media_path, out=target_dir), pkg)


def load_valid_package_overview(
    package_dir: str | Path,
    *,
    expected_version: str = OVERVIEW_VERSION,
    expected_interval: float = DEFAULT_INTERVAL_SECONDS,
) -> dict[str, Any] | None:
    """Return resolved overview metadata if a valid current overview exists on disk."""
    pkg = Path(package_dir).expanduser().resolve()
    meta_path = pkg / _OVERVIEW_SUBDIR / _OVERVIEW_METADATA_NAME
    if not meta_path.is_file() or meta_path.is_symlink():
        return None
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("overview_version") != expected_version:
        return None
    if payload.get("status") != "complete":
        return None
    sampling = payload.get("sampling") or {}
    if sampling.get("mode") != "interval":
        return None
    try:
        if abs(float(sampling.get("interval_seconds")) - float(expected_interval)) > 1e-6:
            return None
    except (TypeError, ValueError):
        return None
    pages = payload.get("pages")
    if not isinstance(pages, list) or not pages:
        return None
    for page in pages:
        rel = page.get("relative_path") if isinstance(page, dict) else None
        if not rel or not (pkg / rel).is_file():
            return None
    whole = payload.get("whole_video_board")
    if isinstance(whole, dict) and whole.get("relative_path"):
        if not (pkg / whole["relative_path"]).is_file():
            return None
    return resolve_overview_paths(payload, pkg)


def ensure_package_overview(
    store,
    asset_id: str,
    *,
    media_path: str | Path | None = None,
    interval: float = DEFAULT_INTERVAL_SECONDS,
    page_size: int = DEFAULT_PAGE_SIZE,
    force: bool = False,
    _already_locked: bool = False,
) -> dict[str, Any]:
    """Ensure a completed package has a valid 1 FPS overview without mutating analysis.json.

    Acquires the per-asset lock when generating so concurrent processes never
    corrupt ``assets/overview``. Preserves ``analysis.json``, ``analysis.md``,
    ``asset.json``, and ``supplements/`` byte-for-byte.
    """
    package_dir = (Path(store.packages_dir) / asset_id).resolve()
    if not package_dir.is_dir():
        return {"status": "failed", "reason": f"找不到资产包目录: {package_dir}", "reused": False, "backfilled": False}

    if not force:
        existing = load_valid_package_overview(package_dir, expected_interval=interval)
        if existing is not None:
            return {**existing, "reused": True, "backfilled": False}

    def _run_unlocked() -> dict[str, Any]:
        if not force:
            existing_inner = load_valid_package_overview(package_dir, expected_interval=interval)
            if existing_inner is not None:
                return {**existing_inner, "reused": True, "backfilled": False}
        source = Path(media_path).expanduser().resolve() if media_path else None
        if source is None or not source.is_file():
            asset_record = store.get_asset(asset_id)
            local = (asset_record.get("media") or {}).get("local_path")
            source = Path(local) if local else None
        if source is None or not source.is_file():
            return {
                "status": "media_offline",
                "reason": "归档原片不可用或离线，无法补齐 1 FPS 总览；原有分析保持不变",
                "reused": False,
                "backfilled": False,
            }
        summary = build_package_overview(source, package_dir, interval=interval, page_size=page_size)
        resolved = resolve_overview_paths(summary, package_dir) or summary
        return {
            **resolved,
            "reused": False,
            "backfilled": summary.get("status") in ("complete", "partial"),
        }

    if _already_locked:
        return _run_unlocked()

    lock_dir = Path(store.root) / ".locks"
    if lock_dir.is_symlink():
        return {"status": "failed", "reason": "资产锁目录为符号链接，拒绝写入", "reused": False, "backfilled": False}
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"{asset_id}.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {
                "status": "failed",
                "reason": "资产有活动写入任务，跳过并发总览补齐",
                "reused": False,
                "backfilled": False,
            }
        return _run_unlocked()
    finally:
        os.close(fd)
