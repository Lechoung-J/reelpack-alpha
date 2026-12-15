import Foundation
import ArgumentParser
import Shared

@main
struct ReelpackCLI: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "reelpack-cli",
        abstract: "Reelpack：分析本地视频并转写为 MD/PDF",
        version: "0.2.3"
    )

    @Argument(help: "可读取的本地视频文件路径（支持 ~；--runtime-check 时无需输入）")
    var input: String?

    @Option(name: .shortAndLong, help: "输出目录（未指定时按持久配置或 ~/Downloads/Reelpack 解析）")
    var outputDir: String?

    @Option(help: "资产库目录；默认按持久配置或输出目录下的 library 解析")
    var libraryRoot: String?

    @Option(help: "显式登记该本地文件对应的规范化来源 URL（自动剥离鉴权/私密参数）")
    var sourceUrl: String?

    @Flag(help: "来源 URL 对应内容变更时显式刷新绑定并保留历史")
    var refreshSource: Bool = false

    @Flag(help: "跳过跨库已有结果复用，在当前指定的输出/库目录独立归档与分析")
    var isolate: Bool = false

    @Option(help: "转录语言代码，默认 auto 自动识别；例如 ja、en、ko、zh")
    var language: String = "auto"

    @Option(help: "转录模型：small 或 large；默认 large（large-v3）")
    var model: String = "large"

    @Option(help: "OCR 后端：auto、macos、ollama、tesseract、rapidocr")
    var ocrBackend: String = "auto"

    @Option(help: "原片 OCR 最大宽度；0 保留源分辨率")
    var ocrMaxWidth: Int = 1920

    @Option(help: "OCR 采样画像：auto（默认）、ad、talk、podcast；由 Agent 查看预览后显式选择，不做内容分类")
    var profile: String = "auto"

    @Option(help: "实验性说话人分离：off（默认）或 auto；auto 需本地 CAM++ 模型，不自动下载")
    var speakers: String = "off"

    @Option(help: "音乐后端：librosa 或显式 BYO panns；不会自动下载权重")
    var musicBackend: String = "librosa"

    @Option(help: "语义整理：off（默认）；显式short或film开启，原文始终保留")
    var rewrite: String = "off"

    @Option(help: "本地Ollama整理模型，须已准备，不自动下载")
    var rewriteModel: String = "qwen2.5:7b"

    @Option(help: "摘要后端：none、ollama、cloud")
    var summaryBackend: String = "none"

    @Option(help: "转录校正后端：none、ollama、cloud")
    var correctionBackend: String = "none"

    @Option(help: "显式 Ollama 后端的模型名称；不代表默认已经运行")
    var visionModel: String = "internvl3.5:4b"

    @Option(help: "PANNs 曲风候选阈值（0..1）")
    var genreThreshold: Double = 0.05

    @Option(help: "PANNs 曲风候选最多项数（1..10）")
    var genreTopK: Int = 3

    @Flag(help: "跳过模型摘要，交由 Agent 读取证据后回答")
    var skipSummary: Bool = false

    @Flag(help: "相同运行签名也重新分析，覆盖同一资产的分析与文稿")
    var force: Bool = false

    @Flag(help: "输出运行时定位与 Python/import/ffmpeg 检测 JSON，然后退出")
    var runtimeCheck: Bool = false

    @Flag(name: .shortAndLong, help: "使用云端 API 替代本地模型")
    var cloud: Bool = false

    @Flag(name: .shortAndLong, help: "同时输出 PDF")
    var pdf: Bool = false

    private static func loadRegistryDefaults() -> (output: String?, library: String?) {
        let env = ProcessInfo.processInfo.environment
        let configDir: URL
        if let explicit = env["REELPACK_CONFIG_DIR"], !explicit.isEmpty {
            configDir = URL(fileURLWithPath: (explicit as NSString).expandingTildeInPath, isDirectory: true)
        } else if let xdg = env["XDG_CONFIG_HOME"], !xdg.isEmpty {
            configDir = URL(fileURLWithPath: (xdg as NSString).expandingTildeInPath, isDirectory: true)
                .appendingPathComponent("reelpack", isDirectory: true)
        } else {
            configDir = FileManager.default.homeDirectoryForCurrentUser
                .appendingPathComponent(".config/reelpack", isDirectory: true)
        }
        let registryURL = configDir.appendingPathComponent("registry.json")
        guard let data = try? Data(contentsOf: registryURL),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return (nil, nil)
        }
        return (object["default_output_root"] as? String, object["default_library_root"] as? String)
    }

    private mutating func resolveOutputAndLibrary() {
        let env = ProcessInfo.processInfo.environment
        let reg = Self.loadRegistryDefaults()
        let explicitOutput = outputDir
        let explicitLibrary = libraryRoot

        let resolvedOutput: String
        if let explicitOutput, !explicitOutput.isEmpty {
            resolvedOutput = URL(fileURLWithPath: (explicitOutput as NSString).expandingTildeInPath, isDirectory: true).standardizedFileURL.path
        } else if let envOut = env["REELPACK_OUTPUT_ROOT"], !envOut.isEmpty {
            resolvedOutput = URL(fileURLWithPath: (envOut as NSString).expandingTildeInPath, isDirectory: true).standardizedFileURL.path
        } else if let regOut = reg.output, !regOut.isEmpty {
            resolvedOutput = URL(fileURLWithPath: (regOut as NSString).expandingTildeInPath, isDirectory: true).standardizedFileURL.path
        } else {
            resolvedOutput = URL(fileURLWithPath: ("~/Downloads/Reelpack" as NSString).expandingTildeInPath, isDirectory: true).standardizedFileURL.path
        }
        outputDir = resolvedOutput

        if let explicitLibrary, !explicitLibrary.isEmpty {
            libraryRoot = URL(fileURLWithPath: (explicitLibrary as NSString).expandingTildeInPath, isDirectory: true).standardizedFileURL.path
        } else if let explicitOutput, !explicitOutput.isEmpty {
            libraryRoot = URL(fileURLWithPath: resolvedOutput, isDirectory: true).appendingPathComponent("library").path
        } else if let envLib = env["REELPACK_LIBRARY_ROOT"], !envLib.isEmpty {
            libraryRoot = URL(fileURLWithPath: (envLib as NSString).expandingTildeInPath, isDirectory: true).standardizedFileURL.path
        } else if let regLib = reg.library, !regLib.isEmpty {
            libraryRoot = URL(fileURLWithPath: (regLib as NSString).expandingTildeInPath, isDirectory: true).standardizedFileURL.path
        } else {
            libraryRoot = URL(fileURLWithPath: resolvedOutput, isDirectory: true).appendingPathComponent("library").path
        }
    }

    mutating func validate() throws {
        if runtimeCheck {
            resolveOutputAndLibrary()
            return
        }
        guard ["small", "large"].contains(model) else {
            throw ValidationError("--model must be small or large (allowed: small|large).")
        }
        guard ["short", "film", "off"].contains(rewrite), ["auto", "macos", "ollama", "tesseract", "rapidocr"].contains(ocrBackend),
              ["auto", "ad", "talk", "podcast"].contains(profile),
              ["off", "auto"].contains(speakers),
              ["librosa", "panns"].contains(musicBackend), (0...8192).contains(ocrMaxWidth),
              ["none", "ollama", "cloud"].contains(summaryBackend),
              ["none", "ollama", "cloud"].contains(correctionBackend),
              genreThreshold.isFinite, (0...1).contains(genreThreshold), (1...10).contains(genreTopK) else {
            throw ValidationError("后端、模型、OCR 宽度、画像或曲风阈值参数无效。请查看 --help。")
        }
        let rawPath = (input ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !rawPath.isEmpty else {
            throw ValidationError("请输入本地视频文件路径；检查安装可使用 --runtime-check。")
        }
        if rawPath.contains("://") || rawPath.lowercased().hasPrefix("www.") {
            throw ValidationError("Reelpack 只处理本地视频文件。请让你的 Agent（或你）先把视频取成本地文件，再传入本地路径。详见 SKILL.md。")
        }
        let path = URL(fileURLWithPath: (rawPath as NSString).expandingTildeInPath).standardizedFileURL.path
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: path, isDirectory: &isDirectory),
              !isDirectory.boolValue,
              FileManager.default.isReadableFile(atPath: path) else {
            throw ValidationError("找不到可读取的本地视频文件，请检查文件路径。")
        }
        input = path
        resolveOutputAndLibrary()
    }

    mutating func run() async throws {
        // Standalone CLI environments are separate from the downloadable App.
        // Respect an explicit runtime, including a checked read-only shared one.
        if ProcessInfo.processInfo.environment["REELPACK_RUNTIME_ROOT"] == nil {
            let root = FileManager.default.homeDirectoryForCurrentUser
                .appendingPathComponent("Library/Application Support/Reelpack/cli-runtime")
                .appendingPathComponent(RuntimePaths.processArchitecture).path
            setenv("REELPACK_RUNTIME_ROOT", root, 0)
        }
        if runtimeCheck {
            var environment = ProcessInfo.processInfo.environment
            if let outputDir { environment["REELPACK_OUTPUT_ROOT"] = outputDir }
            if let libraryRoot { environment["REELPACK_LIBRARY_ROOT"] = libraryRoot }
            let configuration = RuntimeConfiguration.resolve(environment: environment)
            let report = RuntimeDiagnostics.check(configuration: configuration)
            let encoded = try JSONEncoder().encode(report)
            var object = try JSONSerialization.jsonObject(with: encoded) as! [String: Any]
            object["cli_version"] = "0.2.3"
            if let resources = configuration.paths.resourcesRoot,
               let data = try? Data(contentsOf: resources.appendingPathComponent("release-info.json")),
               let build = try? JSONSerialization.jsonObject(with: data) {
                object["build"] = build
            } else {
                object["build"] = ["version": "0.2.3", "source_commit": "unknown"]
            }
            let data = try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
            FileHandle.standardOutput.write(data)
            FileHandle.standardOutput.write(Data("\n".utf8))
            throw ExitCode(report.exitCode)
        }
        guard let input, let outputDir, let libraryRoot else { throw ValidationError("请输入本地视频文件路径。") }
        let runtime = RuntimeConfiguration.resolve()
        try runtime.validateForLaunch()
        let runner = ProcessRunner()

        print("Reelpack CLI v0.2.3")
        print("输入: \(input)")
        print("资产库: \(libraryRoot)")
        print("转录: faster-whisper \(model)；OCR: \(ocrBackend)；画像: \(profile)；基础音频: librosa")
        if musicBackend == "panns" { print("可选音乐标签: PANNs（需要 BYO 模型；缺少时会告知成本并保持未运行，不自动下载）") }
        if summaryBackend != "none" || correctionBackend != "none" || cloud {
            print("摘要/校正为显式选项；实际能力状态以完成摘要和 analysis.json 为准。")
        }
        print()

        var outcome = PipelineOutcome()
        var processError: String?
        let cancellation = CLICancellation(runner: runner)
        defer { cancellation.stop() }
        let stream = runner.run(
                configuration: runtime,
                arguments: [
                    "--input", input,
                    "--output-dir", outputDir,
                    "--library-root", libraryRoot,
                    "--ocr-backend", ocrBackend,
                    "--ocr-max-width", String(ocrMaxWidth),
                    "--profile", profile,
                    "--speakers", speakers,
                    "--music-backend", musicBackend,
                    "--model", model,
                    "--language", language,
                    "--vision-model", visionModel,
                    "--rewrite", rewrite,
                    "--rewrite-model", rewriteModel,
                    "--summary-backend", summaryBackend,
                    "--correction-backend", correctionBackend,
                    "--genre-threshold", String(genreThreshold),
                    "--genre-top-k", String(genreTopK),
                    skipSummary ? "--skip-summary" : "",
                    force ? "--force" : "",
                    cloud ? "--cloud" : "",
                    pdf ? "--pdf" : "",
                    sourceUrl != nil ? "--source-url" : "",
                    sourceUrl ?? "",
                    refreshSource ? "--refresh-source" : "",
                    isolate ? "--isolate" : "",
                ].filter { !$0.isEmpty }
            )
        // run() registers a fresh generation and resets its cancellation flag.
        if cancellation.signalNumber != nil { runner.cancel() }
        do {
            for try await msg in stream {
                outcome.consume(msg)
                switch msg {
                case .progress(let stage, let percent, let message):
                    let bar = progressBar(percent: percent)
                    print("\r[\(bar)] \(stage): \(message)", terminator: "")
                    fflush(stdout)
                case .complete:
                    break // Do not announce success until the process exits normally.
                case .error(_, _, let message):
                    print("\n⚠️ 阶段报告: \(message)")
                }
            }
        } catch {
            processError = error.localizedDescription
        }
        // Stream termination is the cancellation cutoff; freeze the result once.
        let cancelSignal = cancellation.finish()
        if let failure = outcome.failureReason(processError: processError, cancelled: cancelSignal != nil) {
            print("\n❌ 处理未完成: \(failure)")
            if let path = outcome.output?["package"] { print("📦 已报告的结果位置（请核对状态）: \(path)") }
            if let number = cancelSignal { throw ExitCode(128 + number) }
            throw ExitCode.failure
        }
        if let output = outcome.output {
            print("\n")
            for line in CapabilitySummary.lines(from: output["capability_summary"]) { print(line) }
            if !outcome.issues.isEmpty { print("⚠️ 已保存结果；处理中有 \(outcome.issues.count) 条阶段提示，请核对能力状态。") }
            if let reuse = output["reuse"] { print("♻️ \(reuse)") }
            if let library = output["library_root"] { print("📚 资产库: \(library)") }
            if let sha = output["content_sha256"] { print("🔑 SHA-256: \(sha)") }
            if let overviewSummary = output["overview_summary"] { print("🎞️ 全片总览 (1 FPS): \(overviewSummary)") }
            if let overviewBoard = output["overview_board"] { print("🖼️ 总览拼板: \(overviewBoard)") }
            if let overviewMeta = output["overview_metadata"] { print("🧭 总览元数据: \(overviewMeta)") }
            if let pagesJSON = output["overview_pages_json"],
               let data = pagesJSON.data(using: .utf8),
               let pages = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]],
               !pages.isEmpty {
                for page in pages {
                    let idx = page["page_index"] as? Int ?? 0
                    let total = page["page_count"] as? Int ?? pages.count
                    let path = page["path"] as? String ?? ""
                    let start = page["planned_start_seconds"].map { "\($0)" } ?? "?"
                    let end = page["planned_end_seconds"].map { "\($0)" } ?? "?"
                    print("   - 第 \(idx)/\(total) 页 (\(start)s–\(end)s): \(path)")
                }
            }
            if let md = output["markdown"] { print("📄 Markdown: \(md)") }
            if let pdf = output["pdf"] { print("📄 PDF: \(pdf)") }
            if let video = output["video"] { print("🎬 视频: \(video)") }
            if let package = output["package"] { print("📦 资产包: \(package)") }
        }
    }

    private func progressBar(percent: Int) -> String {
        let filled = max(0, min(100, percent)) / 5
        let empty = 20 - filled
        return String(repeating: "█", count: filled) + String(repeating: "░", count: empty)
    }
}

/// Signal handlers only schedule cancellation; ProcessRunner owns child shutdown.
final class CLICancellation: @unchecked Sendable {
    private let lock = NSLock()
    private var received: Int32?
    private var accepting = true
    private var sources: [DispatchSourceSignal] = []
    var signalNumber: Int32? { lock.withLock { received } }

    init(runner: ProcessRunner) {
        for number in [SIGINT, SIGTERM] {
            signal(number, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: number, queue: .global(qos: .userInitiated))
            source.setEventHandler { [weak self] in
                guard let self else { return }
                let shouldCancel = self.lock.withLock {
                    guard self.accepting else { return false }
                    if self.received == nil { self.received = number }
                    return true
                }
                if shouldCancel { runner.cancel() }
            }
            sources.append(source)
            source.resume()
        }
    }
    func finish() -> Int32? {
        lock.withLock { accepting = false; return received }
    }
    func stop() {
        for source in sources { source.cancel() }
        sources.removeAll()
        for number in [SIGINT, SIGTERM] { signal(number, SIG_DFL) }
    }
}
