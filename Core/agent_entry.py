#!/usr/bin/env python3
"""Thin installed `reelpack` entry: native CLI forwarding and read-only evidence lookup.

This module never imports the analysis engine, downloads media, loads models,
performs video analysis. The explicit enrich command updates audio only.
Evidence commands (`frames`/`montage`, `review`, `preview`) reuse the stored
package APIs or decode only the explicit local video they were asked for.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

# Isolated Python (-I) omits the script directory. Only add this entry's
# immutable sibling Core directory; never borrow modules from the caller's cwd.
sys.path.insert(0, str(Path(__file__).resolve().parent))


LOCAL_FILE_GUIDANCE = (
    "Reelpack 只处理本地视频文件。请让你的 Agent（或你）先把视频取成本地文件，"
    "再传入本地路径。详见 SKILL.md。"
)

EVIDENCE_COMMANDS = ("frames", "montage", "review", "motion", "annotate", "supplements")
DEFAULT_LIBRARY_ROOT = "~/Downloads/Reelpack/library"
PREVIEW_BOARD_NAME = "preview-board.jpg"
PREVIEW_METADATA_NAME = "preview.json"


def option_value(arguments, name):
    """Read --name VALUE / --name=VALUE without reimplementing the real parser."""
    for index, argument in enumerate(arguments):
        if argument == name and index + 1 < len(arguments):
            return arguments[index + 1]
        if argument.startswith(name + "="):
            return argument.split("=", 1)[1]
    return None


def existing_library_root(arguments):
    """Return the library root only if a packages directory already exists.

    The asset store constructor creates missing directories, so evidence
    commands reject an absent library before constructing it.
    """
    from library_registry import resolve_default_paths
    explicit_lib = option_value(arguments, "--library-root")
    explicit_out = option_value(arguments, "--output-dir")
    resolved = resolve_default_paths(explicit_output_dir=explicit_out, explicit_library_root=explicit_lib)
    root = Path(resolved["library_root"]).expanduser().resolve()
    return root, (root / "packages").is_dir()


def evidence_main(arguments):
    """Route an evidence command to the real asset CLI without creating a library.

    The asset CLI shares the saved-package argument contract with development
    usage. Help exits inside argparse before any store is constructed.
    """
    command = arguments[0]
    if not any(token in arguments for token in ("--help", "-h")):
        root, present = existing_library_root(arguments)
        if not present:
            print(f"Reelpack {command}: 找不到已有资产库：{root}。"
                  "请先处理本地视频，或指定 --library-root。未创建新库。", file=sys.stderr)
            return 2
    from asset_cli import main as asset_cli_main
    return asset_cli_main(arguments)


def path_within(path, root):
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def preview_library_roots():
    """Existing/default/registered library locations preview output must never touch."""
    from library_registry import candidate_libraries
    roots = list(candidate_libraries())
    explicit = os.environ.get("REELPACK_LIBRARY_ROOT")
    if explicit:
        try:
            p = Path(explicit).expanduser().resolve()
            if p not in roots:
                roots.append(p)
        except OSError:
            pass
    return roots


def preview_conflict(source, output):
    if output == source:
        return "预览输出目录不能是源视频路径本身"
    if path_within(source, output):
        return "预览输出目录不能包含源视频"
    for root in preview_library_roots():
        if path_within(output, root) or path_within(root, output):
            return f"预览输出不能与资产库路径重叠：{root}"
    return None


def prepare_preview_output(output):
    """Return whether this call created the directory; refuse occupied output."""
    if output.exists():
        if not output.is_dir():
            raise ValueError(f"预览输出已存在且不是目录：{output}")
        if any(output.iterdir()):
            raise ValueError(f"预览输出目录非空，拒绝覆盖：{output}")
        return False
    output.mkdir(parents=True)
    return True


def atomic_json(path, value):
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def preview_main(arguments):
    from global_board import DEFAULT_INTERVAL_SECONDS, DEFAULT_PAGE_SIZE, build_global_board

    parser = argparse.ArgumentParser(
        prog="reelpack preview",
        description="不经 ASR/导入，为本地视频生成默认每秒一帧的全片总览拼板与分页元数据；不分类、不选画像、不联网")
    parser.add_argument("source", help="本地视频文件路径")
    parser.add_argument("--output", required=True, help="库外的新目录；帧板和 preview.json 只写到这里")
    parser.add_argument("--interval", type=float, default=None,
                        help=f"时间采样间隔（秒，默认 {DEFAULT_INTERVAL_SECONDS} 秒一帧，独立于镜头边界）")
    parser.add_argument("--frames", type=int, default=None,
                        help="显式固定帧数模式（与 --interval 互斥；解除旧 12..24 限制）")
    parser.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE,
                        help=f"每页最多帧数（默认 {DEFAULT_PAGE_SIZE}）")
    args = parser.parse_args(arguments)
    if args.interval is not None and args.frames is not None:
        parser.error("--interval 与 --frames 不能同时指定")
    if args.frames is not None and args.frames < 1:
        parser.error("--frames 必须为正整数")
    if args.interval is not None and (not (args.interval > 0) or args.interval == float("inf")):
        parser.error("--interval 必须为正有限数")
    if args.page_size < 1:
        parser.error("--page-size 必须为正整数")

    source = Path(args.source).expanduser()
    output = Path(args.output).expanduser()
    if not source.is_file():
        print(f"Reelpack preview: 源视频不存在或不是普通文件：{source}", file=sys.stderr)
        return 2
    try:
        source = source.resolve(strict=True)
        output = output.resolve()
        source_size = source.stat().st_size
    except OSError as exc:
        print(f"Reelpack preview: {exc}", file=sys.stderr)
        return 2
    conflict = preview_conflict(source, output)
    if conflict:
        print(f"Reelpack preview: {conflict}", file=sys.stderr)
        return 2

    created = False
    try:
        created = prepare_preview_output(output)
    except (OSError, ValueError) as exc:
        print(f"Reelpack preview: {exc}", file=sys.stderr)
        return 2

    board = build_global_board(
        source,
        output / PREVIEW_BOARD_NAME,
        interval=args.interval,
        frames=args.frames,
        page_size=args.page_size,
    )
    if board.get("status") not in ("complete", "partial"):
        if created:
            try:
                output.rmdir()  # Only an empty directory this call created.
            except OSError:
                pass
        print(f"Reelpack preview: 无法生成预览帧板：{board.get('reason')}", file=sys.stderr)
        return 2

    metadata_path = output / PREVIEW_METADATA_NAME
    metadata = {
        "command": "preview",
        "status": board["status"],
        "reason": board.get("reason"),
        "overview_version": board.get("overview_version"),
        "source": {"kind": "local_file", "path": str(source),
                   "display_name": source.name, "size_bytes": source_size},
        "output": str(output),
        "board": {
            "path": board["path"],
            "source": "original_media",
            "paginated": len(board.get("pages") or []) > 1,
            "page_count": len(board.get("pages") or []),
            "whole_video_board": board.get("whole_video_board"),
            "whole_video_board_reason": board.get("whole_video_board_reason"),
        },
        "pages": board.get("pages") or [],
        "duration_seconds": board.get("duration_seconds"),
        "media_info": board.get("media_info") or {},
        "sampling": board.get("sampling") or {},
        "counts": board.get("counts") or {},
        "completed_range": board.get("completed_range"),
        "gaps": board.get("gaps") or [],
        "frames": board["frames"],
        "grid": board["grid"],
        "requested_frames": args.frames,
        "requested_interval": DEFAULT_INTERVAL_SECONDS if (args.interval is None and args.frames is None) else args.interval,
        "metadata_path": str(metadata_path),
        "analysis_run": False,
        "network_used": False,
        "model_used": False,
        "content_classified": False,
        "profile_selected": False,
    }
    try:
        atomic_json(metadata_path, metadata)
    except OSError as exc:
        print(f"Reelpack preview: 无法写入元数据：{exc}", file=sys.stderr)
        return 2
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


def read_object(path):
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"资产文件必须是 object: {path.name}")
    return value


def query_library(root, text, limit=20):
    """Literal text lookup over saved transcript/OCR/summary, without analysis."""
    root = Path(root).expanduser().resolve()
    packages = root / "packages"
    if not packages.is_dir():
        raise FileNotFoundError(f"找不到已有资产库：{root}。请先处理本地视频，或指定 --library-root。")
    needle = text.casefold().strip()
    matches, warnings = [], []
    for folder in sorted(packages.iterdir()):
        if not folder.is_dir() or folder.is_symlink() or not folder.name.startswith("asset_"):
            continue
        analysis_path = folder / "analysis.json"
        if not analysis_path.is_file() or analysis_path.is_symlink():
            continue
        try:
            analysis = read_object(analysis_path)
            asset_path = folder / "asset.json"
            asset = read_object(asset_path) if asset_path.is_file() and not asset_path.is_symlink() else {}
            title = (asset.get("source") or {}).get("display_name", folder.name)
            transcript = analysis.get("transcript") or {}
            ocr = analysis.get("ocr") or {}
            segments = [s for s in transcript.get("raw_segments", [])
                        if isinstance(s, dict) and needle in str(s.get("text", "")).casefold()]
            items = [s for s in ocr.get("items", [])
                     if isinstance(s, dict) and needle in str(s.get("text", "")).casefold()]
            other = [str(title), folder.name, str(transcript.get("raw_text", "")),
                     str(transcript.get("corrected_text") or ""),
                     str(ocr.get("reading_text", "")),
                     str((analysis.get("summary") or {}).get("text", ""))]
            if needle and not segments and not items and not any(needle in s.casefold() for s in other):
                continue
            matches.append({
                "asset_id": folder.name, "title": title, "status": analysis.get("status"),
                "analysis_path": str(analysis_path), "package_path": str(folder),
                "transcript_matches": segments[:50], "ocr_matches": items[:50],
                "matches_truncated": len(segments) > 50 or len(items) > 50,
                "shots_count": len((analysis.get("shots") or {}).get("items", [])),
            })
            if len(matches) >= limit:
                break
        except (OSError, ValueError, AttributeError, TypeError):
            warnings.append({"asset_id": folder.name, "reason": "资产 JSON 缺失、损坏或字段类型不匹配；未修改文件"})
    return {"query": text, "mode": "literal_saved_text", "library_root": str(root),
            "count": len(matches), "limit": limit, "results": matches,
            "warnings": warnings, "analysis_run": False, "network_used": False}


def query_main(arguments):
    from library_registry import resolve_default_paths
    parser = argparse.ArgumentParser(prog="reelpack query", description="只读查询已保存的资产包文字；不重新分析或联网")
    parser.add_argument("text", nargs="?", default="", help="文字关键词或 asset_id；省略时列出资产")
    parser.add_argument("--output-dir", default=None, help="与处理命令相同的输出目录，其下 library 为资产库")
    parser.add_argument("--library-root", default=None, help="直接指定已有资产库根目录")
    parser.add_argument("--limit", type=int, default=20, help="最多返回的资产数（1..100）")
    args = parser.parse_args(arguments)
    if not 1 <= args.limit <= 100:
        parser.error("limit 必须在 1..100")
    resolved = resolve_default_paths(explicit_output_dir=args.output_dir, explicit_library_root=args.library_root)
    root = resolved["library_root"]
    try:
        result = query_library(root, args.text, args.limit)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError) as exc:
        print(f"Reelpack query: {exc}", file=sys.stderr)
        return 2


def enrich_main(arguments):
    from library_registry import resolve_default_paths
    parser = argparse.ArgumentParser(prog='reelpack enrich', description='只补已有资产音频或 1 FPS 总览，不重跑转录、镜头或 OCR')
    parser.add_argument('asset_id')
    parser.add_argument('--only', choices=['audio', 'overview'], default='audio')
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--library-root', default=None)
    parser.add_argument('--music-backend', choices=['librosa', 'panns'])
    parser.add_argument('--redraw-board', action='store_true', help='只根据已存 JSON 重绘，不解码媒体')
    args = parser.parse_args(arguments)
    from asset_store import AssetStore
    from asset_enrich import enrich, compact_audio_result
    resolved = resolve_default_paths(explicit_output_dir=args.output_dir, explicit_library_root=args.library_root)
    library = Path(resolved["library_root"])
    if not (library/'packages'/args.asset_id/'analysis.json').is_file():
        print('Reelpack enrich: 找不到已有资产包，未创建新库。', file=sys.stderr)
        return 2
    result = enrich(AssetStore(library), args.asset_id, only=args.only,
                    music_backend=args.music_backend, redraw_board=args.redraw_board)
    output = compact_audio_result(result) if args.only == 'audio' else result
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


def lookup_main(arguments):
    from library_registry import (
        RegistryError,
        lookup_by_file,
        lookup_by_id,
        lookup_by_url,
    )
    parser = argparse.ArgumentParser(
        prog="reelpack lookup",
        description="只读跨库发现与下载前去重检查（按来源 URL、本地文件完整 SHA-256 或资产/短 ID）；不下载、不分析、不改旧包",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--url", help="规范化后在本地来源登记中查找已知资产")
    group.add_argument("--file", help="计算完整 SHA-256 并在默认及已登记库中查找")
    group.add_argument("--id", dest="query_id", help="按 asset_id、完整 SHA-256 或短哈希前缀检索（冲突会显式报告）")
    parser.add_argument("--output-dir", default=None, help="附加检查的输出目录（其下 library）")
    parser.add_argument("--library-root", default=None, help="附加检查的资产库根目录")
    args = parser.parse_args(arguments)

    extras = []
    if args.library_root:
        extras.append(args.library_root)
    if args.output_dir:
        extras.append(Path(args.output_dir).expanduser() / "library")
    try:
        if args.url:
            result = lookup_by_url(args.url, extra_library_roots=extras)
        elif args.file:
            result = lookup_by_file(args.file, extra_library_roots=extras)
        else:
            result = lookup_by_id(args.query_id, extra_library_roots=extras)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (RegistryError, OSError, ValueError) as exc:
        print(f"Reelpack lookup: {exc}", file=sys.stderr)
        return 2


def register_source_main(arguments):
    from library_registry import RegistryError, register_source_url, resolve_default_paths
    parser = argparse.ArgumentParser(
        prog="reelpack register-source",
        description="显式登记来源 URL（及短链/直链别名）与已有资产及完整 SHA-256 的关联；自动剥离鉴权/私密参数",
    )
    parser.add_argument("--url", required=True, help="规范化主来源 URL（http/https）")
    parser.add_argument("--asset-id", required=True, help="目标资产 ID")
    parser.add_argument("--output-dir", default=None, help="资产所在输出目录")
    parser.add_argument("--library-root", default=None, help="资产所在库目录")
    parser.add_argument("--alias", action="append", default=[], help="附加来源别名 URL（可重复指定）")
    parser.add_argument("--title", default=None, help="可选标题")
    parser.add_argument("--platform", default=None, help="可选平台名称")
    parser.add_argument("--refresh", action="store_true", help="来源内容变化时显式刷新绑定并保留旧记录历史")
    args = parser.parse_args(arguments)
    resolved = resolve_default_paths(explicit_output_dir=args.output_dir, explicit_library_root=args.library_root)
    try:
        result = register_source_url(
            args.url,
            args.asset_id,
            resolved["library_root"],
            aliases=args.alias,
            title=args.title,
            platform=args.platform,
            refresh=args.refresh,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 3 if result.get("conflict") else 0
    except (RegistryError, OSError, ValueError) as exc:
        print(f"Reelpack register-source: {exc}", file=sys.stderr)
        return 2


def library_main(arguments):
    from library_registry import (
        RegistryError,
        library_info,
        list_history,
        register_library,
        resolve_default_paths,
        set_default_library,
        verify_library,
    )
    parser = argparse.ArgumentParser(
        prog="reelpack library",
        description="管理共享持久资产库配置、旧库原地登记、跨库历史目录与索引核验",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)
    sub.add_parser("info", help="只读查看持久默认库与已登记库列表")

    set_cmd = sub.add_parser("set-default", help="设置持久默认输出/资产库目录")
    set_cmd.add_argument("path", help="输出目录或资产库目录")
    set_cmd.add_argument("--label", default=None, help="可选标签")

    reg_cmd = sub.add_parser("register", help="原地登记已有旧库（不移动、不删除、不压并 supplements）")
    reg_cmd.add_argument("path", help="旧输出目录或资产库目录")
    reg_cmd.add_argument("--label", default=None, help="可选标签")

    hist_cmd = sub.add_parser("history", help="只读列出跨已登记库的资产历史，支持按来源/短 ID/文件名过滤")
    hist_cmd.add_argument("query", nargs="?", default="", help="可选检索词（URL/短 ID/完整哈希/文件名）")
    hist_cmd.add_argument("--limit", type=int, default=50, help="最多返回条数（1..500）")
    hist_cmd.add_argument("--library-root", default=None, help="附加检查的库根目录")

    ver_cmd = sub.add_parser("verify", help="核对资产库索引与真实资产包；可选先备份后重建损坏索引")
    ver_cmd.add_argument("--output-dir", default=None, help="输出目录")
    ver_cmd.add_argument("--library-root", default=None, help="资产库根目录")
    ver_cmd.add_argument("--rebuild-index", action="store_true", help="先备份 index.json，再根据真实 packages/ 重建索引")

    args = parser.parse_args(arguments)
    try:
        if args.subcommand == "info":
            result = library_info()
        elif args.subcommand == "set-default":
            result = set_default_library(args.path, label=args.label)
        elif args.subcommand == "register":
            result = register_library(args.path, label=args.label)
        elif args.subcommand == "history":
            if not 1 <= args.limit <= 500:
                parser.error("limit 必须在 1..500")
            extras = [args.library_root] if args.library_root else None
            result = list_history(query=args.query, limit=args.limit, extra_library_roots=extras)
        else:
            resolved = resolve_default_paths(explicit_output_dir=args.output_dir, explicit_library_root=args.library_root)
            result = verify_library(resolved["library_root"], rebuild_index=args.rebuild_index)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (RegistryError, OSError, ValueError) as exc:
        print(f"Reelpack library {args.subcommand}: {exc}", file=sys.stderr)
        return 2


def native_cli():
    core = Path(__file__).resolve().parent
    resources = core.parent
    if resources.name == "Resources" and resources.parent.name == "Contents":
        executable = resources.parent / "MacOS/reelpack-cli"
        if executable.is_file():
            return executable
        raise FileNotFoundError("安装包中缺少 reelpack-cli。请重新安装 Reelpack。")
    root = core.parent
    if (root / "release-info.json").is_file():
        executable = root / "bin/reelpack-cli"
        if executable.is_file():
            return executable
        raise FileNotFoundError("standalone 安装中缺少 bin/reelpack-cli。请重新运行 install-cli.sh。")
    # SwiftPM emits `.build/{release,debug}` aliases pointing into
    # `.build/out/Products/...`; older toolchains exposed the architecture
    # directory directly. Check both, keeping release ahead of debug.
    build = root / ".build"
    candidates = []
    for mode in ("release", "debug"):
        candidates.append(build / f"{platform.machine()}-apple-macosx" / mode / "reelpack-cli")
        candidates.append(build / mode / "reelpack-cli")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("未找到 reelpack-cli。请先构建或运行 install-cli.sh。详见 SKILL.md。")


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "query":
        return query_main(arguments[1:])
    if arguments and arguments[0] == "lookup":
        return lookup_main(arguments[1:])
    if arguments and arguments[0] == "register-source":
        return register_source_main(arguments[1:])
    if arguments and arguments[0] == "library":
        return library_main(arguments[1:])
    from runtime_environment import prepare_pipeline_environment
    # Evidence retrieval and preview never need the analysis cache, so they
    # prepare read-only paths and cannot create a library or runtime cache.
    read_only = ('--version' in arguments or '--runtime-check' in arguments or '--help' in arguments or '-h' in arguments
                 or (arguments and arguments[0] in (*EVIDENCE_COMMANDS, "preview")))
    os.environ.update(prepare_pipeline_environment(create=not read_only))
    if arguments and arguments[0] in EVIDENCE_COMMANDS:
        return evidence_main(arguments)
    if arguments and arguments[0] == "preview":
        return preview_main(arguments[1:])
    if arguments and arguments[0] == 'enrich':
        return enrich_main(arguments[1:])
    if arguments and arguments[0] in ("--help", "-h"):
        print("Reelpack: 本地视频 → 资产包\n\nreelpack <本地文件> [--output-dir <目录>] [--source-url <URL>]\n"
              "reelpack preview <本地视频> --output <库外新目录> [--interval 1.0 | --frames N]\n"
              "reelpack lookup (--url <URL> | --file <文件> | --id <ID或短哈希>)\n"
              "reelpack register-source --url <URL> --asset-id <id> [--alias <URL>] [--refresh]\n"
              "reelpack library (info | set-default <目录> | register <旧库目录> | history [词] | verify [--rebuild-index])\n"
              "reelpack query [--output-dir <目录>] <关键词>\n"
              "reelpack frames <asset_id> --start <秒> --end <秒> [--interval 0.1] --library-root <库>\n"
              "reelpack montage <asset_id> --shot <id> --library-root <库>\n"
              "reelpack review <asset_id> --start <秒> --end <秒> --output <库外新目录> --library-root <库>\n"
              "reelpack motion <asset_id> --start <秒> --end <秒> --library-root <库> [--save]\n"
              "reelpack annotate <asset_id> --input <注释JSON> --library-root <库>\n"
              "reelpack supplements <asset_id> --library-root <库> [--id <ID>]\n"
              "reelpack enrich <asset_id> --only audio|overview [--output-dir <目录>]\n\n"
              "处理命令参数由 reelpack-cli 提供；Agent 使用说明见 SKILL.md。", flush=True)
    try:
        executable = native_cli()
        # Argument arrays and an absolute executable path avoid shell interpretation.
        return subprocess.call([str(executable), *arguments], env=dict(os.environ))
    except OSError as exc:
        print(f"Reelpack: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
