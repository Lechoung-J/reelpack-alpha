"""Cross-session library discovery, source registry, and exact SHA-256 deduplication contracts.

Exercises real cold subprocesses, real ffmpeg clips, real file locks, and real
filesystem persistence in isolated temporary homes/config dirs.
Never touches the user's real ~/Downloads/Reelpack or ~/.config/reelpack.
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
import threading
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "Core"
if str(CORE) not in sys.path:
    sys.path.insert(0, str(CORE))

import core
from asset_contract import empty_analysis
from asset_store import AssetStore, sha256_file
from asset_supplements import list_supplements, save_annotations
from library_registry import (
    library_info,
    list_history,
    lookup_by_file,
    lookup_by_id,
    lookup_by_sha256,
    lookup_by_url,
    normalize_source_url,
    register_library,
    register_source_url,
    registry_path,
    set_default_library,
    verify_library,
)
from pipeline_state import run_signature


FFMPEG = shutil.which("ffmpeg")


def _encode(path: Path, color: str = "blue", seconds: float = 3.0):
    subprocess.run(
        [FFMPEG, "-nostdin", "-v", "error", "-f", "lavfi",
         "-i", f"color=c={color}:s=320x180:r=5", "-t", str(seconds),
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
         "-y", str(path)],
        check=True, capture_output=True, text=True, timeout=60,
    )


def _run_entry(arguments: list[str], home: Path, config_dir: Path, extra_env: dict | None = None):
    env = dict(os.environ)
    env["HOME"] = str(home)
    env["REELPACK_CONFIG_DIR"] = str(config_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["REELPACK_CACHE_ROOT"] = str(home / "cache")
    env.pop("REELPACK_LIBRARY_ROOT", None)
    env.pop("REELPACK_OUTPUT_ROOT", None)
    env.update(extra_env or {})
    return subprocess.run(
        [sys.executable, "-B", str(CORE / "agent_entry.py"), *arguments],
        capture_output=True, text=True, timeout=180, env=env,
    )


def _make_complete_package(lib_root: Path, media_file: Path, *, analysis_version: str = "agent-video-v1.0",
                           with_overview: bool = True, ocr_backend: str = "tesseract"):
    store = AssetStore(lib_root)
    imp = store.import_file(media_file)
    aid = imp["asset_id"]
    sha = imp["content_sha256"]
    analysis = empty_analysis(aid, {"kind": "local_file"}, {"duration_seconds": 3.0})
    analysis["status"] = "complete"
    analysis["analysis_version"] = analysis_version
    analysis["engine"] = {"product": "Reelpack CLI", "version": "0.2.1-legacy", "pipeline_revision": "0.2.1"}
    analysis["run_signature"] = run_signature(sha, {"ocr_backend": ocr_backend})
    for cap, sec in (("transcription", "transcript"), ("shots", "shots"), ("ocr", "ocr")):
        analysis["capabilities"][cap]["status"] = "complete"
        analysis[sec]["status"] = "complete"
    store.save_analysis(aid, analysis)
    if with_overview and FFMPEG:
        from global_board import build_package_overview
        build_package_overview(media_file, Path(imp["package_dir"]))
    return store, aid, sha, Path(imp["package_dir"])


@unittest.skipUnless(FFMPEG, "ffmpeg is required for real video fixtures")
class LibraryReuseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixtures = tempfile.TemporaryDirectory(prefix="rp-reuse-fixtures-")
        root = Path(cls.fixtures.name)
        cls.video_a = root / "clip_a.mp4"
        cls.video_b = root / "clip_b.mp4"
        _encode(cls.video_a, "blue", 3.0)
        _encode(cls.video_b, "red", 3.0)

    @classmethod
    def tearDownClass(cls):
        cls.fixtures.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="rp-reuse-work-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.home = self.root / "home"
        self.cfg = self.root / "config"
        self.home.mkdir()
        self.env_patch = patch.dict(os.environ, {
            "HOME": str(self.home),
            "REELPACK_CONFIG_DIR": str(self.cfg),
            "REELPACK_CACHE_ROOT": str(self.home / "cache"),
        })
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)
        for key in ("REELPACK_LIBRARY_ROOT", "REELPACK_OUTPUT_ROOT", "XDG_CONFIG_HOME"):
            if key in os.environ:
                p = patch.dict(os.environ, {}, clear=False)
                p.start()
                os.environ.pop(key, None)
                self.addCleanup(p.stop)

    # B1: Two independent cold subprocesses run the exact same local video -> second reuses
    def test_b1_two_cold_subprocesses_reuse_without_reanalysis(self):
        out_dir = self.root / "out_b1"
        script = f"""
import json, sys
from unittest.mock import patch
sys.path.insert(0, {str(CORE)!r})
import core
msgs = []
with patch.object(core, 'emit', side_effect=lambda m: msgs.append(dict(m))), \\
     patch.object(core, 'check_dependencies', return_value=[]), \\
     patch.object(core, 'probe_audio_track', return_value={{'status':'complete','present':False}}), \\
     patch.object(core, 'detect_shots', return_value=({{'status':'complete','backend':'stub','items':[]}}, [])) as shots, \\
     patch.object(core, 'extract_frames', return_value=[(0.5, b'jpg')]), \\
     patch('ocr_tesseract.recognize_frames', return_value={{'status':'complete','backend':'tesseract','model':'stub','params':{{}},'items':[],'errors':[]}}) as ocr:
    core.main(['--input', {str(self.video_a)!r}, '--output-dir', {str(out_dir)!r}, '--ocr-backend', 'tesseract'])
    comp = [m for m in msgs if m['type'] == 'complete'][0]['output']
    print(json.dumps({{'output': comp, 'shots_calls': shots.call_count, 'ocr_calls': ocr.call_count}}))
"""
        env = dict(os.environ)
        p1 = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True, env=env, check=True)
        r1 = json.loads(p1.stdout)
        self.assertFalse(r1["output"]["cached"])
        self.assertEqual(r1["shots_calls"], 1)
        self.assertEqual(r1["ocr_calls"], 1)
        media_dir = out_dir / "library" / "media" / "originals"
        originals_before = sorted(str(p.relative_to(media_dir)) for p in media_dir.rglob("*") if p.is_file())
        md_files_before = sorted(p.name for p in out_dir.glob("*.md"))

        p2 = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True, env=env, check=True)
        r2 = json.loads(p2.stdout)
        self.assertTrue(r2["output"]["cached"])
        self.assertEqual(r2["shots_calls"], 0)
        self.assertEqual(r2["ocr_calls"], 0)
        self.assertEqual(r2["output"]["asset_id"], r1["output"]["asset_id"])
        self.assertEqual(r2["output"]["content_sha256"], r1["output"]["content_sha256"])
        self.assertEqual(r2["output"]["package"], r1["output"]["package"])
        self.assertEqual(
            sorted(str(p.relative_to(media_dir)) for p in media_dir.rglob("*") if p.is_file()),
            originals_before,
        )
        self.assertEqual(sorted(p.name for p in out_dir.glob("*.md")), md_files_before)

    # B2 & B3: Renamed/copied file + multiple URL aliases + secret stripping + pre-download URL hit
    def test_b2_b3_renamed_copy_and_url_aliases_with_secret_stripping(self):
        out_dir = self.root / "shared_out"
        lib = out_dir / "library"
        set_default_library(out_dir)
        _, aid, sha, pkg = _make_complete_package(lib, self.video_a, with_overview=True)
        before_analysis = (pkg / "analysis.json").read_bytes()

        # Register URL containing secrets & tracking params + short alias
        raw_url = "https://user:supersecret@Example.com:443/watch?v=vid123&p=2&token=LEAK_TOK&xsec_token=LEAK_XSEC&utm_source=share#t=10"
        short_alias = "https://short.example/abc123?cookie=LEAK_COOKIE&fbclid=xyz"
        reg_proc = _run_entry(
            ["register-source", "--url", raw_url, "--asset-id", aid, "--library-root", str(lib),
             "--alias", short_alias, "--title", "Sample Clip", "--platform", "example"],
            self.home, self.cfg,
        )
        self.assertEqual(reg_proc.returncode, 0, reg_proc.stderr)
        reg_res = json.loads(reg_proc.stdout)
        self.assertEqual(reg_res["status"], "registered")
        self.assertEqual(reg_res["normalized_url"], "https://example.com/watch?p=2&v=vid123")
        # Secrets must NEVER appear in persisted registry.json
        raw_registry = registry_path().read_text(encoding="utf-8")
        for secret in ("supersecret", "LEAK_TOK", "LEAK_XSEC", "LEAK_COOKIE"):
            self.assertNotIn(secret, raw_registry)

        # B3: Pre-download lookup via main URL (different query order + different secret) AND via short alias
        for query_url in (
            "https://example.com/watch?p=2&v=vid123&token=NEW_SECRET",
            "https://short.example/abc123?utm_medium=chat",
        ):
            proc = _run_entry(["lookup", "--url", query_url], self.home, self.cfg)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            hit = json.loads(proc.stdout)
            self.assertTrue(hit["found"])
            self.assertTrue(hit["reusable"])
            self.assertEqual(hit["action"], "reuse_existing")
            self.assertEqual(hit["asset_id"], aid)
            self.assertEqual(hit["content_sha256"], sha)
            self.assertTrue(hit["overview_ready"])
            self.assertIn("下载前命中", hit["reuse_reason"])

        # B2: Copied & renamed file in another folder locates exact same asset
        renamed_dir = self.root / "elsewhere"
        renamed_dir.mkdir()
        renamed_copy = renamed_dir / "completely_different_name.mp4"
        shutil.copy2(self.video_a, renamed_copy)
        orig_bytes = renamed_copy.read_bytes()

        file_proc = _run_entry(["lookup", "--file", str(renamed_copy)], self.home, self.cfg)
        self.assertEqual(file_proc.returncode, 0, file_proc.stderr)
        file_hit = json.loads(file_proc.stdout)
        self.assertTrue(file_hit["found"])
        self.assertEqual(file_hit["asset_id"], aid)
        self.assertEqual(file_hit["content_sha256"], sha)
        self.assertIn("https://example.com/watch?p=2&v=vid123", file_hit["source_aliases"])
        self.assertEqual(renamed_copy.read_bytes(), orig_bytes)
        self.assertEqual((pkg / "analysis.json").read_bytes(), before_analysis)

    # B4: URL content refresh conflict/explicit refresh + short-hash prefix collision + 24-hex collision
    def test_b4_url_refresh_and_short_hash_collisions(self):
        lib = self.root / "lib_b4"
        set_default_library(lib)
        store, aid_a, sha_a, pkg_a = _make_complete_package(lib, self.video_a, with_overview=False)
        _, aid_b, sha_b, pkg_b = _make_complete_package(lib, self.video_b, with_overview=False)
        self.assertNotEqual(sha_a, sha_b)

        url = "https://example.com/video/42"
        r1 = register_source_url(url, aid_a, lib)
        self.assertEqual(r1["status"], "registered")

        # Binding same URL to DIFFERENT full SHA-256 without --refresh -> explicit conflict (exit 3)
        conflict_proc = _run_entry(
            ["register-source", "--url", url, "--asset-id", aid_b, "--library-root", str(lib)],
            self.home, self.cfg,
        )
        self.assertEqual(conflict_proc.returncode, 3)
        conflict = json.loads(conflict_proc.stdout)
        self.assertEqual(conflict["status"], "source_content_changed")
        self.assertTrue(conflict["conflict"])
        # Active binding still points to A
        self.assertEqual(lookup_by_url(url)["content_sha256"], sha_a)

        # Explicit --refresh updates active binding, records A in history, leaves pkg_a untouched
        pkg_a_before = (pkg_a / "analysis.json").read_bytes()
        refresh_proc = _run_entry(
            ["register-source", "--url", url, "--asset-id", aid_b, "--library-root", str(lib), "--refresh"],
            self.home, self.cfg,
        )
        self.assertEqual(refresh_proc.returncode, 0, refresh_proc.stderr)
        refreshed = json.loads(refresh_proc.stdout)
        self.assertEqual(refreshed["status"], "refreshed")
        self.assertEqual(len(refreshed["record"]["history"]), 1)
        self.assertEqual(refreshed["record"]["history"][0]["content_sha256"], sha_a)
        self.assertEqual(lookup_by_url(url)["content_sha256"], sha_b)
        self.assertEqual((pkg_a / "analysis.json").read_bytes(), pkg_a_before)

        # Short-hash prefix collision: inject two synthetic packages sharing first 8 hex chars
        shared_prefix = "deadbeef"
        sha_c1 = shared_prefix + "1" * 56
        sha_c2 = shared_prefix + "2" * 56
        for idx, s in enumerate((sha_c1, sha_c2), start=1):
            cid = f"asset_{s[:24]}"
            pdir = lib / "packages" / cid
            pdir.mkdir(parents=True, exist_ok=True)
            (pdir / "asset.json").write_text(json.dumps({
                "schema_version": "1.0", "asset_id": cid, "created_at": "2026-12-15T00:00:00Z",
                "source": {"kind": "local_file", "display_name": f"col_{idx}.mp4"},
                "content": {"sha256": s, "size_bytes": 10},
                "media": {"relative_path": f"media/originals/{cid}/col_{idx}.mp4", "status": "archived"},
            }), encoding="utf-8")
        col_res = lookup_by_id(shared_prefix, extra_library_roots=[lib])
        self.assertFalse(col_res["found"])
        self.assertTrue(col_res["collision"])
        self.assertEqual(col_res["status"], "ambiguous_short_hash")
        self.assertEqual(len(col_res["candidates"]), 2)

        # 24-hex prefix collision inside AssetStore.import_file() must NOT overwrite distinct file
        real_sha = sha256_file(self.video_a)
        fake_same_24 = real_sha[:24] + ("0" if real_sha[24] != "0" else "1") + real_sha[25:]
        col_lib = self.root / "lib_col24"
        col_store = AssetStore(col_lib)
        slot_id = f"asset_{real_sha[:24]}"
        slot_dir = col_lib / "packages" / slot_id
        slot_dir.mkdir(parents=True)
        (slot_dir / "asset.json").write_text(json.dumps({
            "schema_version": "1.0", "asset_id": slot_id, "created_at": "2026-12-15T00:00:00Z",
            "source": {"kind": "local_file", "display_name": "other.mp4"},
            "content": {"sha256": fake_same_24, "size_bytes": 1},
            "media": {"relative_path": f"media/originals/{slot_id}/other.mp4", "status": "archived"},
        }), encoding="utf-8")
        (col_lib / "index.json").write_text(json.dumps({
            "index_version": 1, "schema_version": "1.0",
            "assets": {slot_id: {"asset_id": slot_id, "content_sha256": fake_same_24,
                                 "created_at": "2026-12-15T00:00:00Z", "package_relative_path": f"packages/{slot_id}"}},
        }), encoding="utf-8")
        imp_col = col_store.import_file(self.video_a)
        self.assertTrue(imp_col["prefix_collision_avoided"])
        self.assertEqual(imp_col["asset_id"], f"asset_{real_sha}")
        # Original colliding slot was NOT overwritten
        self.assertEqual(json.loads((slot_dir / "asset.json").read_text())["content"]["sha256"], fake_same_24)

    # B5: Explicit different --output-dir still discovers registered library; old library registered in place
    def test_b5_cross_library_discovery_and_old_library_registration_in_place(self):
        old_out = self.root / "old_archive"
        old_lib = old_out / "library"
        _, aid, sha, old_pkg = _make_complete_package(old_lib, self.video_a, with_overview=True)
        old_files_before = sorted(str(p.relative_to(old_lib)) for p in old_lib.rglob("*") if p.is_file())

        # Register old library in place (no move/delete)
        reg_proc = _run_entry(["library", "register", str(old_out), "--label", "legacy"], self.home, self.cfg)
        self.assertEqual(reg_proc.returncode, 0, reg_proc.stderr)
        reg_info = json.loads(reg_proc.stdout)
        self.assertFalse(reg_info["moved_or_deleted"])
        self.assertEqual(reg_info["asset_count"], 1)

        # Running core.main with a DIFFERENT explicit --output-dir discovers and reuses old_lib in place!
        second_out = self.root / "session_two_out"
        messages = []
        with patch.object(core, "emit", side_effect=lambda m: messages.append(dict(m))), \
             patch.object(core, "check_dependencies", return_value=[]), \
             patch.object(core, "detect_shots", side_effect=AssertionError("must not reanalyze")):
            core.main(["--input", str(self.video_a), "--output-dir", str(second_out), "--ocr-backend", "tesseract"])
        comp = [m for m in messages if m["type"] == "complete"][0]["output"]
        self.assertTrue(comp["cached"])
        self.assertEqual(comp["asset_id"], aid)
        self.assertEqual(comp["library_root"], str(old_lib.resolve()))
        self.assertIn("matched_content_sha256_in_registered_library", comp["reuse_reason"])
        # Second output dir did NOT silently build a duplicate library!
        self.assertFalse((second_out / "library").exists())
        # Original old library files untouched
        self.assertEqual(sorted(str(p.relative_to(old_lib)) for p in old_lib.rglob("*") if p.is_file()), old_files_before)

        # Duplicate across two old libraries: register second library -> reports duplicates without deleting/merging
        dup_out = self.root / "dup_old_archive"
        dup_lib = dup_out / "library"
        _make_complete_package(dup_lib, self.video_a, with_overview=False)
        dup_reg = register_library(dup_out, label="dup-legacy")
        self.assertEqual(len(dup_reg["duplicates"]), 1)
        self.assertEqual(dup_reg["duplicates"][0]["action_taken"], "recorded_in_place_no_delete_or_merge")
        self.assertTrue(old_pkg.is_dir())
        self.assertTrue((dup_lib / "packages" / aid).is_dir())

    # B6 & B9: Missing media, corrupt index recovery, old package overview-only backfill, read-only & version preservation
    def test_b6_b9_corrupt_index_media_offline_and_readonly_version_preservation(self):
        lib = self.root / "lib_b6"
        set_default_library(lib, as_library_root=True)
        store, aid, sha, pkg = _make_complete_package(
            lib, self.video_a, analysis_version="agent-video-v0.9-old", with_overview=False
        )
        save_annotations(lib, aid, {
            "schema": "reelpack.agent-annotations", "schema_version": 1,
            "asset_id": aid, "author": "legacy-agent",
            "assertions": [{
                "assertion_id": "keep-1", "kind": "person_role", "status": "unknown",
                "person_id": None, "value": None, "reasoning": "old",
                "uncertainty": "unknown", "confidence": None,
                "evidence_refs": [{"kind": "media_range", "start": 0.0, "end": 1.0}],
            }],
        })
        protected = [pkg / "analysis.json", pkg / "analysis.md", pkg / "asset.json"] + list((pkg / "supplements").glob("*.json"))
        before_bytes = {p: p.read_bytes() for p in protected}

        # 1. Lookup reports real old version + backfill_overview_only without mutating package bytes
        hit = lookup_by_sha256(sha)
        self.assertTrue(hit["found"])
        self.assertEqual(hit["action"], "backfill_overview_only")
        self.assertEqual(hit["analysis_version"], "agent-video-v0.9-old")
        self.assertEqual(hit["engine"]["version"], "0.2.1-legacy")
        self.assertEqual({p: p.read_bytes() for p in protected}, before_bytes)

        # 2. Corrupt index.json is explicitly reported, never silently treated as empty, and rebuilds after backup
        (lib / "index.json").write_text("{corrupt json", encoding="utf-8")
        ver_bad = verify_library(lib, rebuild_index=False)
        self.assertTrue(ver_bad["index_corrupt"])
        self.assertFalse(ver_bad["healthy"])
        self.assertEqual(ver_bad["package_count"], 1)

        ver_rebuilt = verify_library(lib, rebuild_index=True)
        self.assertTrue(ver_rebuilt["rebuilt_index"])
        self.assertTrue(Path(ver_rebuilt["index_backup_path"]).is_file())
        ver_after = verify_library(lib, rebuild_index=False)
        self.assertFalse(ver_after["index_corrupt"])
        self.assertTrue(ver_after["healthy"])

        # 3. Missing archived media is honestly reported as media_offline
        media_file = Path(store.get_asset(aid)["media"]["local_path"])
        media_file.unlink()
        ver_offline = verify_library(lib)
        self.assertTrue(any(i["kind"] == "media_offline" for i in ver_offline["issues"]))
        hit_offline = lookup_by_sha256(sha)
        self.assertEqual(hit_offline["media_status"], "offline")

        # All protected files still untouched & supplement remains current
        self.assertEqual({p: p.read_bytes() for p in protected}, before_bytes)
        self.assertEqual(list_supplements(lib, aid)["supplements"][0]["relationship"]["status"], "current")

    # B7: Two concurrent cold processes submit the exact same file -> only 1 analyzes, other waits & reuses
    def test_b7_concurrent_first_time_submission_single_analysis_and_consistent_index(self):
        out_dir = self.root / "out_b7"
        worker_script = f"""
import json, sys, time
from unittest.mock import patch
sys.path.insert(0, {str(CORE)!r})
import core
msgs = []
def slow_shots(video_path, pkg_dir):
    time.sleep(0.8)
    return ({{'status':'complete','backend':'stub','items':[]}}, [])
with patch.object(core, 'emit', side_effect=lambda m: msgs.append(dict(m))), \\
     patch.object(core, 'check_dependencies', return_value=[]), \\
     patch.object(core, 'probe_audio_track', return_value={{'status':'complete','present':False}}), \\
     patch.object(core, 'detect_shots', side_effect=slow_shots) as shots, \\
     patch.object(core, 'extract_frames', return_value=[(0.5, b'jpg')]), \\
     patch('ocr_tesseract.recognize_frames', return_value={{'status':'complete','backend':'tesseract','model':'stub','params':{{}},'items':[],'errors':[]}}):
    core.main(['--input', {str(self.video_a)!r}, '--output-dir', {str(out_dir)!r}, '--ocr-backend', 'tesseract'])
    comp = [m for m in msgs if m['type'] == 'complete'][0]['output']
    print(json.dumps({{'cached': comp['cached'], 'waited': comp.get('waited_for_active_writer', False),
                       'asset_id': comp['asset_id'], 'shots_calls': shots.call_count}}))
"""
        env = dict(os.environ)
        p1 = subprocess.Popen([sys.executable, "-B", "-c", worker_script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        p2 = subprocess.Popen([sys.executable, "-B", "-c", worker_script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        o1, e1 = p1.communicate(timeout=60)
        o2, e2 = p2.communicate(timeout=60)
        self.assertEqual(p1.returncode, 0, e1)
        self.assertEqual(p2.returncode, 0, e2)
        r1, r2 = json.loads(o1), json.loads(o2)
        self.assertEqual(r1["asset_id"], r2["asset_id"])
        # Exactly one ran shots/analysis and one reused!
        self.assertEqual(r1["shots_calls"] + r2["shots_calls"], 1)
        self.assertEqual(sorted([r1["cached"], r2["cached"]]), [False, True])
        # Library index and package verify healthy
        ver = verify_library(out_dir / "library")
        self.assertTrue(ver["healthy"], ver)
        self.assertEqual(ver["package_count"], 1)

    # B8: User discovery (library info / history) works read-only without creating config or library
    def test_b8_readonly_discovery_and_history_search_across_sessions(self):
        # On a fresh home/config, read-only commands create NOTHING
        info_proc = _run_entry(["library", "info"], self.home, self.cfg)
        self.assertEqual(info_proc.returncode, 0, info_proc.stderr)
        self.assertFalse(self.cfg.exists())
        self.assertFalse((self.home / "Downloads").exists())

        hist_empty = _run_entry(["library", "history"], self.home, self.cfg)
        self.assertEqual(hist_empty.returncode, 0, hist_empty.stderr)
        self.assertFalse(self.cfg.exists())

        # Populate and query by short ID, URL, and filename in a cold subprocess
        out_dir = self.root / "my_library_home"
        set_default_library(out_dir)
        _, aid, sha, _ = _make_complete_package(out_dir / "library", self.video_a, with_overview=True)
        register_source_url("https://example.com/reel/999", aid, out_dir / "library", title="Demo Reel")

        for q in (sha[:8], "example.com/reel/999", "clip_a.mp4"):
            h_proc = _run_entry(["library", "history", q], self.home, self.cfg)
            self.assertEqual(h_proc.returncode, 0, h_proc.stderr)
            h_data = json.loads(h_proc.stdout)
            self.assertEqual(h_data["count"], 1, f"query={q}")
            self.assertEqual(h_data["items"][0]["asset_id"], aid)
            self.assertEqual(h_data["default_output_root"], str(out_dir.resolve()))


if __name__ == "__main__":
    unittest.main()
