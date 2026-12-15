"""On-demand boards from stored evidence or original media; analysis is never modified."""
from __future__ import annotations

import math
from pathlib import Path
import re
import subprocess
import uuid

from asset_store import AssetStoreError, _safe_relative_path


_PTS_RE = re.compile(r"pts_time:([+-]?\d+(?:\.\d+)?)")
_PTS_N0_RE = re.compile(r"\bn:\s*0\b[^\n]*?\bpts_time:([+-]?\d+(?:\.\d+)?)")
MAX_INTERVAL_FRAMES = 600


def _extract_detail_frame(media_path: Path, timestamp: float, destination: Path, *, full_res: bool = True):
    """Decode one frame without modifying the source and capture real decoded pts_time."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    vf = "showinfo" if full_res else "scale='if(gte(iw,ih),min(iw,960),-2)':'if(gte(iw,ih),-2,min(ih,960))',showinfo"
    result = subprocess.run([
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "info",
        "-ss", f"{max(0.0, float(timestamp)):.6f}",
        "-i", str(media_path),
        "-copyts",
        "-frames:v", "1",
        "-vf", vf,
        "-q:v", "2",
        "-y", str(destination),
    ], capture_output=True, text=True, timeout=60)
    if result.returncode != 0 or not destination.is_file() or destination.stat().st_size == 0:
        destination.unlink(missing_ok=True)
        return None
    n0_match = _PTS_N0_RE.search(result.stderr or "")
    if n0_match:
        actual_pts = round(float(n0_match.group(1)), 3)
    else:
        pts_matches = _PTS_RE.findall(result.stderr or "")
        actual_pts = round(float(pts_matches[0]), 3) if pts_matches else None
    try:
        from PIL import Image
        with Image.open(destination) as image:
            width, height = image.size
    except Exception:
        destination.unlink(missing_ok=True)
        return None
    return width, height, actual_pts


def _nearest_evidence_timestamp(evidence_frames: list[dict], target: float) -> float | None:
    if not evidence_frames:
        return None
    nearest = min(evidence_frames, key=lambda item: abs(float(item["timestamp"]) - target))
    return float(nearest["timestamp"])


def _dense_interval_board(store, asset_id: str, start: float, end: float, interval: float, *,
                          grid: int = 9, full_res: bool = False) -> dict:
    """Read-only dense sub-second extraction for [start, end] at explicit interval."""
    start_f, end_f, step = float(start), float(end), float(interval)
    if not all(math.isfinite(x) for x in (start_f, end_f, step)) or start_f < 0 or end_f <= start_f or step <= 0:
        raise AssetStoreError("区间与间隔必须满足 0 <= start < end 且 interval > 0")

    asset = store.get_asset(asset_id)
    duration = ((asset.get("analysis") or {}).get("video") or {}).get("duration_seconds")
    if isinstance(duration, (int, float)) and math.isfinite(duration) and duration > 0 and start_f > duration:
        raise AssetStoreError("起始时间超过媒体时长")

    media = asset.get("media") or {}
    media_path = Path(media["local_path"]) if media.get("local_path") else None
    if not media_path or not media_path.is_file():
        raise AssetStoreError("归档原片离线，无法按时间间隔补取帧")

    hi = min(end_f, float(duration) - 1e-3) if isinstance(duration, (int, float)) and duration > 0 else end_f
    if hi < start_f:
        hi = start_f
    count = math.floor((hi - start_f + 1e-9) / step) + 1
    if count > MAX_INTERVAL_FRAMES:
        raise AssetStoreError(f"单次加密取帧超过上限 {MAX_INTERVAL_FRAMES} 帧，请缩小区间或增大间隔")
    planned_times = [round(start_f + idx * step, 6) for idx in range(count)]

    # Existing stored evidence frames for explicit evidence_timestamp cross-reference (read-only).
    # Prefer frames inside [start, end], falling back to nearest evidence across the whole package.
    all_evidence_frames = sorted(
        [
            e for e in ((asset.get("analysis") or {}).get("evidence") or [])
            if isinstance(e, dict) and e.get("kind") in ("frame", "image") and e.get("timestamp") is not None
        ],
        key=lambda f: float(f["timestamp"]),
    )
    try:
        stored_range = store.query_time(asset_id, start_f, end_f)
        evidence_frames = sorted(stored_range.get("images") or [], key=lambda f: f["timestamp"]) or all_evidence_frames
    except AssetStoreError:
        evidence_frames = all_evidence_frames

    package = (store.packages_dir / asset_id).resolve()
    run = uuid.uuid4().hex[:12]
    run_dir = package / "boards" / f"dense_{run}"
    run_dir.mkdir(parents=True, exist_ok=True)

    items = []
    for idx, planned in enumerate(planned_times):
        frame_path = run_dir / f"frame_{idx:04d}_{planned:.3f}.jpg"
        extracted = _extract_detail_frame(media_path, planned, frame_path, full_res=full_res)
        ev_ts = _nearest_evidence_timestamp(evidence_frames, planned)
        if extracted is None:
            items.append({
                "index": idx,
                "planned_timestamp": round(planned, 3),
                "actual_timestamp": None,
                "evidence_timestamp": ev_ts,
                "timestamp": round(planned, 3),
                "status": "failed",
                "source": "original",
                "relative_path": None,
                "absolute_path": None,
                "width": None,
                "height": None,
                "resolution": None,
                "reason": f"无法在 {planned:.3f}s 解码原片帧",
            })
            continue
        width, height, actual_pts = extracted
        items.append({
            "index": idx,
            "planned_timestamp": round(planned, 3),
            "actual_timestamp": actual_pts,
            "evidence_timestamp": ev_ts,
            "timestamp": actual_pts if actual_pts is not None else round(planned, 3),
            "status": "complete",
            "source": "original",
            "relative_path": str(frame_path.relative_to(package)),
            "absolute_path": str(frame_path.resolve()),
            "width": width,
            "height": height,
            "resolution": f"{width}x{height}",
        })

    succeeded = [item for item in items if item["status"] == "complete"]
    if not succeeded:
        raise AssetStoreError("加密区间内未能解码任何原片帧")

    pages = []
    try:
        from PIL import Image, ImageDraw, ImageOps

        columns = 3 if grid == 9 else 4
        rows_per_page = math.ceil(grid / columns)
        for page_start in range(0, len(succeeded), grid):
            used = succeeded[page_start : page_start + grid]
            actual_rows = math.ceil(len(used) / columns)
            board = Image.new("RGB", (columns * 384, actual_rows * 240), "#151515")
            draw = ImageDraw.Draw(board)
            for idx, frame in enumerate(used):
                with Image.open(frame["absolute_path"]) as image:
                    tile = ImageOps.contain(image.convert("RGB"), (384, 216))
                x, y = (idx % columns) * 384, (idx // columns) * 240
                board.paste(tile, (x + (384 - tile.width) // 2, y + (216 - tile.height) // 2))
                act = frame["actual_timestamp"]
                label = (
                    f"@{frame['planned_timestamp']:.2f}s src:{act:.2f}s"
                    if act is not None
                    else f"@{frame['planned_timestamp']:.2f}s"
                )
                draw.text((x + 6, y + 219), label, fill="white")
            board_path = run_dir / f"board_{page_start // grid + 1:03d}.jpg"
            board.save(board_path, quality=92)
            pages.append({
                "page_index": page_start // grid + 1,
                "absolute_path": str(board_path.resolve()),
                "relative_path": str(board_path.relative_to(package)),
                "frames": used,
            })
    except ImportError:
        pages = []

    return {
        "asset_id": asset_id,
        "view": "dense",
        "source": "original",
        "full_res": bool(full_res),
        "range": [round(start_f, 3), round(end_f, 3)],
        "interval": step,
        "grid": grid,
        "status": "complete" if len(succeeded) == len(items) else "partial",
        "counts": {
            "planned": len(items),
            "decoded": len(succeeded),
            "failed": len(items) - len(succeeded),
        },
        "pages": pages,
        "frames": items,
    }


def frame_board(store, asset_id, *, view='overview', shot=None, start=None, end=None,
                timestamp=None, grid=9, full_res=False, interval=None):
    if interval is not None:
        if shot:
            shot_data = store.query_shot(asset_id, shot)
            start = shot_data["query"]["start"]
            end = shot_data["query"]["end"]
        if start is None or end is None:
            raise AssetStoreError('指定 --interval 时需要 --start/--end 或 --shot')
        return _dense_interval_board(store, asset_id, start, end, interval, grid=grid, full_res=full_res)

    if shot:
        result = store.query_shot(asset_id, shot)
    elif start is not None and end is not None:
        result = store.query_time(asset_id, start, end)
    else:
        raise AssetStoreError('需要 --shot 或 --start/--end')
    package = store.packages_dir / asset_id
    frames = sorted(result['images'], key=lambda f: f['timestamp'])
    if not frames:
        if view == 'detail' and full_res and timestamp is not None:
            asset = store.get_asset(asset_id)
            media = asset.get('media') or {}
            media_path = Path(media['local_path']) if media.get('local_path') else None
            if media_path and media_path.is_file():
                planned_ts = round(float(timestamp), 3)
                detail_path = package / 'boards' / f'detail_{planned_ts:.3f}_{uuid.uuid4().hex[:8]}.jpg'
                extracted = _extract_detail_frame(media_path, planned_ts, detail_path, full_res=True)
                if extracted:
                    width, height, actual_pts = extracted
                    all_ev = [
                        e for e in ((asset.get('analysis') or {}).get('evidence') or [])
                        if isinstance(e, dict) and e.get('kind') in ('frame', 'image') and e.get('timestamp') is not None
                    ]
                    evidence_ts = _nearest_evidence_timestamp(all_ev, planned_ts)
                    item = {
                        'kind': 'image',
                        'timestamp': actual_pts if actual_pts is not None else planned_ts,
                        'planned_timestamp': planned_ts,
                        'actual_timestamp': actual_pts,
                        'evidence_timestamp': evidence_ts,
                        'relative_path': str(detail_path.relative_to(package)),
                        'absolute_path': str(detail_path.resolve()),
                        'width': width,
                        'height': height,
                        'resolution': f'{width}x{height}',
                        'source': 'original',
                    }
                    return {
                        'asset_id': asset_id,
                        'view': view,
                        'absolute_path': str(detail_path.resolve()),
                        'relative_path': str(detail_path.relative_to(package)),
                        'planned_timestamp': planned_ts,
                        'actual_timestamp': actual_pts,
                        'evidence_timestamp': evidence_ts,
                        'frames': [item],
                        'width': width,
                        'height': height,
                        'resolution': item['resolution'],
                        'source': 'original',
                    }
        raise AssetStoreError('范围内没有图片证据')
    if view == 'detail':
        candidates = frames if timestamp is not None else [f for f in frames if f.get('keyframe')] or frames
        target = timestamp if timestamp is not None else candidates[len(candidates)//2]['timestamp']
        evidence = min(candidates, key=lambda f: abs(f['timestamp'] - target))
        path = _safe_relative_path(package, evidence['relative_path'])
        if not path.is_file():
            raise AssetStoreError('图片证据文件缺失')
        source, width, height, actual_pts = 'proxy', None, None, None
        if full_res:
            media = store.get_asset(asset_id).get('media') or {}
            media_path = Path(media['local_path']) if media.get('local_path') else None
            if media_path and media_path.is_file():
                detail_path = package / 'boards' / f'detail_{target:.3f}_{uuid.uuid4().hex[:8]}.jpg'
                extracted = _extract_detail_frame(media_path, target, detail_path, full_res=True)
                if extracted:
                    width, height, actual_pts = extracted
                    path, source = detail_path, 'original'
        if width is None:
            try:
                from PIL import Image
                with Image.open(path) as image:
                    width, height = image.size
            except Exception:
                width = height = None
        # Detail lookup returns runtime metadata only. Saving the read-time
        # migrated analysis here would change package bytes and stale supplements.
        planned_ts = round(float(target), 3)
        evidence_ts = evidence['timestamp']
        item = {
            **evidence,
            'planned_timestamp': planned_ts,
            'actual_timestamp': actual_pts,
            'evidence_timestamp': evidence_ts,
            'relative_path': str(path.relative_to(package)),
            'absolute_path': str(path.resolve()),
            'width': width,
            'height': height,
            'resolution': f'{width}x{height}' if width and height else None,
            'source': source,
        }
        return {
            'asset_id': asset_id,
            'view': view,
            'absolute_path': str(path.resolve()),
            'relative_path': str(path.relative_to(package)),
            'planned_timestamp': planned_ts,
            'actual_timestamp': actual_pts,
            'evidence_timestamp': evidence_ts,
            'frames': [item],
            'width': width,
            'height': height,
            'resolution': item['resolution'],
            'source': source,
        }
    try:
        from PIL import Image, ImageOps, ImageDraw
    except ImportError as exc:
        raise AssetStoreError('图片板需要 Pillow；请使用包含 Pillow 的 Python') from exc
    paths, all_used = [], []
    columns = 3 if grid == 9 else 4
    folder = package / 'boards'
    folder.mkdir(exist_ok=True)
    run = uuid.uuid4().hex[:12]
    for page in range(0, len(frames), grid):
        used = frames[page:page+grid]
        board = Image.new('RGB', (columns*384, 3*240), '#151515')
        draw = ImageDraw.Draw(board)
        for index, frame in enumerate(used):
            source_path = _safe_relative_path(package, frame['relative_path'])
            with Image.open(source_path) as image:
                tile = ImageOps.contain(image.convert('RGB'), (384, 216))
            x, y = index % columns * 384, index // columns * 240
            board.paste(tile, (x+(384-tile.width)//2, y))
            draw.text((x+6, y+219), f"{frame['timestamp']:.3f}s", fill='white')
        path = folder / f'{run}_{page//grid+1:03d}.jpg'
        board.save(path, quality=92)
        paths.append({'absolute_path': str(path.resolve()), 'relative_path': str(path.relative_to(package)), 'frames': used})
        all_used.extend(used)
    return {'asset_id': asset_id, 'view': view, 'grid': grid, 'pages': paths, 'frames': all_used}
