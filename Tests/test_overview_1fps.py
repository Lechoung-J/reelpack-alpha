"""Default 1 FPS whole-video overview board and sub-second inspection contracts.

Uses real local ffmpeg/ffprobe synthetic fixtures and real PIL image read-back.
No network access or heavy ML model inference is required.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "Core"
if str(CORE) not in sys.path:
    sys.path.insert(0, str(CORE))

import core
from asset_contract import empty_analysis, validate_analysis
from asset_enrich import enrich, review
from asset_store import AssetStore, sha256_file
from asset_supplements import list_supplements, save_annotations
from frame_board import frame_board
from global_board import (
    OVERVIEW_VERSION,
    build_global_board,
    build_package_overview,
    ensure_package_overview,
    load_valid_package_overview,
)
from pipeline_state import run_signature


FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


def _encode(path: Path, filter_expr: str, duration: float, *, extra_in=None, extra_out=None):
    cmd = [
        FFMPEG, "-nostdin", "-v", "error",
        *(extra_in or []),
        "-f", "lavfi", "-i", filter_expr,
        "-t", f"{duration}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        *(extra_out or []),
        "-y", str(path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=120)


def _run_entry(arguments: list[str], home: Path, extra_env: dict | None = None):
    env = dict(os.environ)
    env["HOME"] = str(home)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["REELPACK_CACHE_ROOT"] = str(home / "cache")
    env.pop("REELPACK_LIBRARY_ROOT", None)
    env.pop("REELPACK_OUTPUT_ROOT", None)
    env.update(extra_env or {})
    return subprocess.run(
        [sys.executable, "-B", str(CORE / "agent_entry.py"), *arguments],
        capture_output=True, text=True, timeout=180, env=env,
    )


@unittest.skipUnless(FFMPEG and FFPROBE, "ffmpeg and ffprobe are required")
class Overview1FPSTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="rp-1fps-fixtures-")
        root = Path(cls.tmp.name)
        cls.v90 = root / "clip_90s.mp4"
        cls.v120 = root / "clip_120s.mp4"
        cls.v200 = root / "clip_200s.mp4"
        cls.v_mg = root / "single_shot_mg_12s.mp4"
        cls.v_static = root / "static_10s.mp4"
        cls.v_04 = root / "short_0p4s.mp4"
        cls.v_24 = root / "short_2p4s.mp4"
        cls.v_lowfps = root / "lowfps_0p5_6s.mp4"
        cls.v_rot = root / "rotated_portrait_4s.mp4"
        cls.v_vfr = root / "vfr_irregular_5s.mp4"
        cls.v_15 = root / "detail_15s.mp4"

        _encode(cls.v90, "testsrc2=size=320x180:rate=5", 90)
        _encode(cls.v120, "testsrc2=size=320x180:rate=5", 120)
        _encode(cls.v200, "testsrc2=size=240x136:rate=4", 200)
        # Continuous smooth colour/hue shift (single shot, no hard cut)
        _encode(cls.v_mg, "color=c=red:s=320x180:r=10,hue=H=t*30", 12)
        # Completely static solid colour (must NOT drop repeated seconds)
        _encode(cls.v_static, "color=c=0x224466:s=320x180:r=5", 10)
        _encode(cls.v_04, "testsrc2=size=320x180:rate=10", 0.4)
        _encode(cls.v_24, "testsrc2=size=320x180:rate=10", 2.4)
        _encode(cls.v_lowfps, "testsrc2=size=320x180:rate=0.5", 6)

        # True VFR video with irregular frame intervals (select irregular timestamps, passthrough)
        subprocess.run(
            [FFMPEG, "-nostdin", "-v", "error", "-f", "lavfi",
             "-i", "testsrc2=size=320x180:rate=10:duration=5",
             "-vf", "select='eq(n,0)+eq(n,4)+eq(n,13)+eq(n,27)+eq(n,38)+eq(n,46)'",
             "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "ultrafast",
             "-pix_fmt", "yuv420p", "-y", str(cls.v_vfr)],
            check=True, capture_output=True, text=True, timeout=60,
        )

        base_rot = root / "rot_base.mp4"
        _encode(base_rot, "testsrc2=size=320x180:rate=10", 4)
        subprocess.run(
            [FFMPEG, "-nostdin", "-v", "error", "-display_rotation", "90",
             "-i", str(base_rot), "-c", "copy", "-y", str(cls.v_rot)],
            check=True, capture_output=True, text=True, timeout=60,
        )
        _encode(cls.v_15, "testsrc2=size=640x360:rate=20", 15)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.work = tempfile.TemporaryDirectory(prefix="rp-1fps-work-")
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name)
        self.home = self.root / "home"
        self.home.mkdir()

    # A1: 90s and 120s default preview + CLI pipeline (no 16/24 cap)
    def test_a1_90s_and_120s_default_preview_plan_exact_seconds(self):
        from PIL import Image
        for video, expected in ((self.v90, 90), (self.v120, 120)):
            with self.subTest(expected=expected):
                out_dir = self.root / f"preview_{expected}"
                proc = _run_entry(["preview", str(video), "--output", str(out_dir)], self.home)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                payload = json.loads(proc.stdout)
                self.assertEqual(payload["status"], "complete")
                self.assertEqual(payload["overview_version"], OVERVIEW_VERSION)
                self.assertEqual(payload["sampling"]["mode"], "interval")
                self.assertEqual(payload["sampling"]["interval_seconds"], 1.0)
                self.assertEqual(payload["counts"]["planned"], expected)
                self.assertEqual(payload["counts"]["mapped"], expected)
                self.assertEqual(payload["counts"]["in_boards"], expected)
                self.assertEqual(payload["counts"]["missing"], 0)
                self.assertEqual(payload["counts"]["failed"], 0)
                self.assertEqual(len(payload["frames"]), expected)
                self.assertEqual(payload["frames"][0]["planned_timestamp"], 0.0)
                self.assertEqual(payload["frames"][-1]["planned_timestamp"], float(expected - 1))
                # Whole-video board exists AND 2 pages exist (60 + remainder)
                self.assertIsNotNone(payload["board"]["whole_video_board"])
                whole_path = Path(payload["board"]["whole_video_board"]["path"])
                self.assertTrue(whole_path.is_file())
                with Image.open(whole_path) as im:
                    im.verify()
                pages = payload["pages"]
                self.assertEqual(len(pages), 2)
                self.assertEqual(sum(p["frame_count"] for p in pages), expected)
                for page in pages:
                    with Image.open(page["path"]) as im:
                        im.verify()

    # A2: Single-shot continuous gradient/MG clip gets full 1 FPS coverage
    def test_a2_single_shot_continuous_motion_does_not_depend_on_cuts(self):
        lib = self.root / "lib_mg"
        out_dir = self.root / "out_mg"
        messages = []
        with patch.object(core, "emit", side_effect=lambda m: messages.append(dict(m))), \
             patch.object(core, "check_dependencies", return_value=[]), \
             patch.object(core, "probe_audio_track", return_value={"status": "complete", "present": False}), \
             patch.object(core, "detect_shots", return_value=(
                 {"status": "complete", "backend": "stub", "items": [{"shot_id": "shot_0001", "start": 0.0, "end": 12.0}]},
                 [],
             )), \
             patch.object(core, "extract_frames", return_value=[]):
            core.main(["--input", str(self.v_mg), "--output-dir", str(out_dir), "--library-root", str(lib)])
        comp = [m for m in messages if m["type"] == "complete"][0]["output"]
        self.assertEqual(comp["overview_status"], "complete")
        meta = json.loads(Path(comp["overview_metadata"]).read_text(encoding="utf-8"))
        self.assertEqual(meta["counts"]["planned"], 12)
        self.assertEqual(meta["counts"]["mapped"], 12)
        self.assertTrue(meta["sampling"]["independent_of_shots"])
        self.assertEqual(len(meta["frames"]), 12)
        # Analysis markdown exposes the overview section
        md_text = Path(comp["markdown"]).read_text(encoding="utf-8")
        self.assertIn("全片总览帧板", md_text)

    # A3: Static video retains every second without similarity deduplication
    def test_a3_static_frames_preserve_full_second_index(self):
        out = self.root / "static_board" / "overview.jpg"
        result = build_global_board(self.v_static, out)
        self.assertEqual(result["status"], "complete", result.get("reason"))
        self.assertFalse(result["sampling"]["visual_deduplication"])
        self.assertEqual(result["counts"]["planned"], 10)
        self.assertEqual(result["counts"]["mapped"], 10)
        self.assertEqual([f["planned_timestamp"] for f in result["frames"]], [float(i) for i in range(10)])

    # A4: Long video (200s) paginates completely; first/middle/last pages verified
    def test_a4_long_video_pagination_first_middle_last_pages(self):
        from PIL import Image
        out = self.root / "long200" / "overview.jpg"
        result = build_global_board(self.v200, out)
        self.assertEqual(result["status"], "complete", result.get("reason"))
        self.assertEqual(result["counts"]["planned"], 200)
        self.assertEqual(result["counts"]["mapped"], 200)
        self.assertEqual(result["counts"]["in_boards"], 200)
        self.assertIsNone(result["whole_video_board"])
        self.assertTrue(result["whole_video_board_reason"])
        pages = result["pages"]
        self.assertEqual(len(pages), 4)
        self.assertEqual([p["frame_count"] for p in pages], [60, 60, 60, 20])
        for idx in (0, 1, 2, 3):  # first, middle, last
            p = pages[idx]
            self.assertEqual(p["page_index"], idx + 1)
            self.assertEqual(p["page_count"], 4)
            p_path = Path(p["path"])
            self.assertTrue(p_path.is_file())
            with Image.open(p_path) as im:
                self.assertEqual(im.size, (p["grid"]["frame_width"], p["grid"]["frame_height"]))
                im.verify()
        # Contiguous frame index coverage 0..199 with no overlap or omission
        self.assertEqual(pages[0]["frame_index_start"], 0)
        self.assertEqual(pages[-1]["frame_index_end"], 199)
        for a, b in zip(pages, pages[1:]):
            self.assertEqual(a["frame_index_end"] + 1, b["frame_index_start"])

    # A5: 0.4s, 2.4s, rotated portrait, <1 FPS source reuse, budget partial, corrupt
    def test_a5_edge_cases_short_portrait_lowfps_partial_corrupt(self):
        from PIL import Image
        r04 = build_global_board(self.v_04, self.root / "r04" / "board.jpg")
        self.assertEqual(r04["status"], "complete")
        self.assertEqual(r04["counts"]["planned"], 1)
        self.assertEqual(r04["frames"][0]["planned_timestamp"], 0.0)

        r24 = build_global_board(self.v_24, self.root / "r24" / "board.jpg")
        self.assertEqual(r24["status"], "complete")
        self.assertEqual(r24["counts"]["planned"], 3)
        self.assertEqual([f["planned_timestamp"] for f in r24["frames"]], [0.0, 1.0, 2.0])

        # Rotated 90deg video decoded upright as portrait (height > width)
        rrot = build_global_board(self.v_rot, self.root / "rrot" / "board.jpg")
        self.assertEqual(rrot["status"], "complete")
        self.assertEqual(rrot["media_info"]["orientation"], "portrait")
        self.assertGreater(rrot["media_info"]["decoded_sample_height"], rrot["media_info"]["decoded_sample_width"])
        self.assertGreater(rrot["grid"]["tile_height"], rrot["grid"]["tile_width"])
        with Image.open(rrot["path"]) as im:
            im.verify()

        # Low-FPS (0.5fps 6s -> 3 real frames at 0, 2, 4; 6 planned seconds; 3 reused_source)
        rlow = build_global_board(self.v_lowfps, self.root / "rlow" / "board.jpg")
        self.assertEqual(rlow["status"], "complete")
        self.assertEqual(rlow["counts"]["planned"], 6)
        self.assertEqual(rlow["counts"]["decoded_unique"], 3)
        self.assertEqual(rlow["counts"]["reused_source_frames"], 3)
        # Reused second t=1.0 must point to real source PTS 0.0, NEVER fabricated 1.0
        f1 = rlow["frames"][1]
        self.assertEqual(f1["planned_timestamp"], 1.0)
        self.assertTrue(f1["reused_source_frame"])
        self.assertAlmostEqual(f1["actual_timestamp"], 0.0, delta=0.05)

        # VFR video preserves real non-integer source PTS rather than faking planned seconds
        rvfr = build_global_board(self.v_vfr, self.root / "rvfr" / "board.jpg")
        self.assertEqual(rvfr["status"], "complete")
        self.assertGreaterEqual(rvfr["counts"]["planned"], 4)
        # Frame at planned 1.0s should reflect real VFR PTS ~1.3s, NOT fake 1.0s
        vfr_f1 = rvfr["frames"][1]
        self.assertEqual(vfr_f1["planned_timestamp"], 1.0)
        self.assertIsNotNone(vfr_f1["actual_timestamp"])
        self.assertGreater(abs(vfr_f1["actual_timestamp"] - 1.0), 0.1)

        # Budget cap produces explicit partial status with gaps, never claims complete,
        # AND stops ffmpeg decoding at process_end (D4 regression)
        rpart = build_global_board(self.v90, self.root / "rpart" / "board.jpg", max_frames=10)
        self.assertEqual(rpart["status"], "partial")
        self.assertEqual(rpart["counts"]["planned"], 90)
        self.assertEqual(rpart["counts"]["mapped"], 10)
        self.assertLessEqual(rpart["counts"]["decoded_unique"], 11)
        self.assertEqual(rpart["counts"]["failed"], 80)
        self.assertEqual(len(rpart["gaps"]), 80)
        self.assertEqual(rpart["completed_range"], [0.0, 9.0])

    # A6: 10-11s at 0.1s dense inspection with distinct planned/actual/evidence timestamps & read-only protection
    def test_a6_dense_subsecond_inspection_and_readonly_protection(self):
        from PIL import Image
        store = AssetStore(self.root / "lib_a6")
        imp = store.import_file(self.v_15)
        aid = imp["asset_id"]
        pkg = Path(imp["package_dir"])
        (pkg / "evidence").mkdir()
        Image.new("RGB", (160, 90), "green").save(pkg / "evidence/p10.jpg")
        analysis = empty_analysis(aid, {"kind": "local_file"}, {"duration_seconds": 15.0})
        analysis["shots"]["items"] = [{"shot_id": "shot_1", "start": 0.0, "end": 15.0}]
        analysis["evidence"] = [
            {"evidence_id": "ev_10", "kind": "image", "timestamp": 10.25,
             "relative_path": "evidence/p10.jpg", "shot_id": "shot_1", "keyframe": True}
        ]
        store.save_analysis(aid, analysis)
        save_annotations(store.root, aid, {
            "schema": "reelpack.agent-annotations", "schema_version": 1,
            "asset_id": aid, "author": "test-agent",
            "assertions": [{
                "assertion_id": "a1", "kind": "person_role", "status": "unknown",
                "person_id": None, "value": None, "reasoning": "not visible",
                "uncertainty": "unknown", "confidence": None,
                "evidence_refs": [{"kind": "media_range", "start": 10.0, "end": 11.0}],
            }],
        })
        protected = [pkg / "analysis.json", pkg / "analysis.md", pkg / "asset.json"] + list((pkg / "supplements").glob("*.json"))
        before = {p: p.read_bytes() for p in protected}

        # 1. Dense frames --interval 0.1 over 10..11s -> 11 frames with exact n:0 PTS (D1 regression)
        dense = frame_board(store, aid, start=10.0, end=11.0, interval=0.1, full_res=True)
        self.assertEqual(dense["status"], "complete")
        self.assertEqual(dense["counts"]["planned"], 11)
        self.assertEqual(dense["counts"]["decoded"], 11)
        self.assertEqual(dense["frames"][0]["planned_timestamp"], 10.0)
        self.assertEqual(dense["frames"][0]["actual_timestamp"], 10.0)
        self.assertEqual(dense["frames"][-1]["planned_timestamp"], 11.0)
        self.assertEqual(dense["frames"][-1]["actual_timestamp"], 11.0)
        for item in dense["frames"]:
            self.assertIsNotNone(item["actual_timestamp"])
            self.assertAlmostEqual(item["actual_timestamp"], item["planned_timestamp"], delta=0.005)
            self.assertEqual(item["evidence_timestamp"], 10.25)
            self.assertTrue(Path(item["absolute_path"]).is_file())
            with Image.open(item["absolute_path"]) as im:
                self.assertEqual(im.size, (640, 360))

        # 2. Detail full-res distinguishes planned / actual / evidence timestamps (exact n:0 PTS)
        detail = frame_board(store, aid, view="detail", start=10.0, end=11.0, timestamp=10.6, full_res=True)
        self.assertEqual(detail["source"], "original")
        self.assertEqual(detail["planned_timestamp"], 10.6)
        self.assertEqual(detail["actual_timestamp"], 10.6)
        self.assertEqual(detail["evidence_timestamp"], 10.25)

        # 2b. Detail full-res works even in an interval with NO pre-stored shot evidence inside [start, end] (D3)
        detail_outside = frame_board(store, aid, view="detail", start=12.0, end=13.0, timestamp=12.5, full_res=True)
        self.assertEqual(detail_outside["source"], "original")
        self.assertEqual(detail_outside["planned_timestamp"], 12.5)
        self.assertEqual(detail_outside["actual_timestamp"], 12.5)
        self.assertEqual(detail_outside["evidence_timestamp"], 10.25)

        # 3. Review at 0.1s interval with skip_ocr=True on no-audio clip reports audio_status=no_audio_track (D3)
        rev_out = self.root / "review_10_11"
        rev = review(store, aid, 10.0, 11.0, rev_out, padding=0.0, interval=0.1, skip_ocr=True)
        self.assertEqual(rev["status"], "complete")
        self.assertEqual(rev["audio_status"], "no_audio_track")
        self.assertEqual(len(rev["items"]), 11)
        self.assertEqual(rev["items"][0]["actual_timestamp"], 10.0)
        self.assertEqual(rev["items"][-1]["actual_timestamp"], 11.0)
        self.assertEqual(rev["items"][0]["evidence_timestamp"], 10.25)
        self.assertTrue(Path(rev["board_path"]).is_file())

        # All protected files untouched byte-for-byte & supplement stays current
        self.assertEqual({p: p.read_bytes() for p in protected}, before)
        listing = list_supplements(store.root, aid)
        self.assertEqual(listing["supplements"][0]["relationship"]["status"], "current")

    # A7: Old completed package missing overview -> backfilled on cache hit without recomputing ASR/OCR/shots/audio
    def test_a7_old_cached_package_backfills_overview_only_then_reuses(self):
        lib = self.root / "lib_a7"
        out_dir = self.root / "out_a7"
        store = AssetStore(lib)
        imp = store.import_file(self.v_static)
        aid = imp["asset_id"]
        pkg = Path(imp["package_dir"])

        analysis = empty_analysis(aid, {"kind": "local_file"}, {"duration_seconds": 10.0})
        analysis["status"] = "complete"
        analysis["run_signature"] = run_signature(sha256_file(self.v_static), {"ocr_backend": "tesseract"})
        for cap, sec in (("transcription", "transcript"), ("shots", "shots"), ("ocr", "ocr")):
            analysis["capabilities"][cap]["status"] = "complete"
            analysis[sec]["status"] = "complete"
        store.save_analysis(aid, analysis)
        save_annotations(lib, aid, {
            "schema": "reelpack.agent-annotations", "schema_version": 1,
            "asset_id": aid, "author": "old-agent",
            "assertions": [{
                "assertion_id": "keep-current", "kind": "person_role", "status": "unknown",
                "person_id": None, "value": None, "reasoning": "old package",
                "uncertainty": "unknown", "confidence": None,
                "evidence_refs": [{"kind": "media_range", "start": 0.0, "end": 2.0}],
            }],
        })
        protected_a7 = [pkg / "analysis.json", pkg / "analysis.md", pkg / "asset.json"] + list((pkg / "supplements").glob("*.json"))
        protected_before = {p: p.read_bytes() for p in protected_a7}
        self.assertIsNone(load_valid_package_overview(pkg))

        # First call: cache hit -> backfills overview only; costly stages NOT called; all protected bytes unchanged (D2)
        messages = []
        with patch.object(core, "emit", side_effect=lambda m: messages.append(dict(m))), \
             patch.object(core, "check_dependencies", return_value=[]), \
             patch.object(core, "transcribe_audio", side_effect=AssertionError("ASR must not run")), \
             patch.object(core, "detect_shots", side_effect=AssertionError("shots must not run")), \
             patch.object(core, "analyze_audio_isolated", side_effect=AssertionError("audio must not run")), \
             patch.object(core, "extract_frames", side_effect=AssertionError("OCR frames must not run")):
            core.main(["--input", str(self.v_static), "--output-dir", str(out_dir),
                       "--library-root", str(lib), "--ocr-backend", "tesseract"])
        first_out = [m for m in messages if m["type"] == "complete"][0]["output"]
        self.assertTrue(first_out["cached"])
        self.assertTrue(first_out["overview_backfilled"])
        self.assertFalse(first_out["overview_reused"])
        self.assertEqual(first_out["overview_status"], "complete")
        self.assertTrue(Path(first_out["overview_board"]).is_file())
        self.assertEqual({p: p.read_bytes() for p in protected_a7}, protected_before)
        self.assertEqual(list_supplements(lib, aid)["supplements"][0]["relationship"]["status"], "current")

        # Second call: reuses newly backfilled overview with zero decoding
        messages.clear()
        with patch.object(core, "emit", side_effect=lambda m: messages.append(dict(m))), \
             patch.object(core, "check_dependencies", return_value=[]), \
             patch("global_board.build_package_overview", side_effect=AssertionError("must not rebuild overview")):
            core.main(["--input", str(self.v_static), "--output-dir", str(out_dir),
                       "--library-root", str(lib), "--ocr-backend", "tesseract"])
        second_out = [m for m in messages if m["type"] == "complete"][0]["output"]
        self.assertTrue(second_out["cached"])
        self.assertTrue(second_out["overview_reused"])
        self.assertFalse(second_out["overview_backfilled"])
        self.assertEqual({p: p.read_bytes() for p in protected_a7}, protected_before)

        # Explicit enrich --only overview also works and keeps all protected files unchanged
        enr = enrich(store, aid, only="overview")
        self.assertTrue(enr["reused"])
        self.assertTrue(enr["protected_sections_unchanged"])
        self.assertEqual({p: p.read_bytes() for p in protected_a7}, protected_before)

    # A8: CLI mutual exclusion for --interval and --frames
    def test_a8_preview_rejects_mutually_exclusive_interval_and_frames(self):
        proc = _run_entry(
            ["preview", str(self.v_24), "--output", str(self.root / "bad"), "--interval", "1.0", "--frames", "12"],
            self.home,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("不能同时指定", proc.stderr)


if __name__ == "__main__":
    unittest.main()
