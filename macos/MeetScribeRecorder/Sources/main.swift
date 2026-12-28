import AVFoundation
import AppKit
import CoreGraphics
import CoreMedia
import Foundation
import ScreenCaptureKit

// MARK: - Data Models

struct ProbeWindow: Codable {
    let windowId: UInt32
    let ownerPid: Int32
    let ownerName: String
    let title: String
    let layer: Int
    let x: Double
    let y: Double
    let width: Double
    let height: Double
    let isOnScreen: Bool
}

struct ProbeApp: Codable {
    let bundleId: String
    let localizedName: String
    let pid: Int32
    let isActive: Bool
}

struct ProbeDisplay: Codable {
    let displayId: UInt32
    let width: Int
    let height: Int
    let isMain: Bool
}

struct ProbeResult: Codable {
    let targetBundleId: String
    let apps: [ProbeApp]
    let windows: [ProbeWindow]
    let displays: [ProbeDisplay]
    let screenRecordingGranted: Bool
    let microphoneStatus: String
}

struct RecordConfig {
    var outputDir: URL
    var targetBundleId: String = "com.tencent.meeting"
    var mode: String = "display" // display | window
    var fps: Int = 10
    var maxWidth: Int = 1920
    var bitrate: Int = 2_500_000
    var recordMic: Bool = true
    var recordVideo: Bool = true
    var targetAppAudioOnly: Bool = false
    var durationSeconds: Double = 0
}

// MARK: - Helpers

func printJSON<T: Encodable>(_ value: T) {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    if let data = try? encoder.encode(value), let text = String(data: data, encoding: .utf8) {
        print(text)
    }
}

func emitEvent(_ dict: [String: Any]) {
    if let data = try? JSONSerialization.data(withJSONObject: dict, options: []),
       let line = String(data: data, encoding: .utf8) {
        print(line)
        fflush(stdout)
    }
}

func microphoneAuthString() -> String {
    switch AVCaptureDevice.authorizationStatus(for: .audio) {
    case .authorized: return "authorized"
    case .denied: return "denied"
    case .restricted: return "restricted"
    case .notDetermined: return "not_determined"
    @unknown default: return "unknown"
    }
}

func fail(_ message: String, code: Int32 = 1) -> Never {
    fputs("ERROR: \(message)\n", stderr)
    exit(code)
}

func parseArgs() -> (String, [String: String], Set<String>) {
    let args = Array(CommandLine.arguments.dropFirst())
    guard let cmd = args.first else {
        return ("help", [:], [])
    }
    var opts: [String: String] = [:]
    var flags: Set<String> = []
    var i = 1
    while i < args.count {
        let token = args[i]
        if token.hasPrefix("--") {
            let key = String(token.dropFirst(2))
            if i + 1 < args.count && !args[i + 1].hasPrefix("--") {
                opts[key] = args[i + 1]
                i += 2
            } else {
                flags.insert(key)
                i += 1
            }
        } else {
            i += 1
        }
    }
    return (cmd, opts, flags)
}

func probeEnvironment(targetBundleId: String) -> ProbeResult {
    let running = NSWorkspace.shared.runningApplications.filter {
        $0.bundleIdentifier == targetBundleId
    }
    let apps = running.map {
        ProbeApp(
            bundleId: $0.bundleIdentifier ?? "",
            localizedName: $0.localizedName ?? "",
            pid: $0.processIdentifier,
            isActive: $0.isActive
        )
    }
    let pids = Set(running.map { $0.processIdentifier })

    var windows: [ProbeWindow] = []
    if !pids.isEmpty {
        let rawList = CGWindowListCopyWindowInfo([.excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? []
        for info in rawList {
            guard let pid = info[kCGWindowOwnerPID as String] as? Int32, pids.contains(pid) else {
                continue
            }
            let bounds = info[kCGWindowBounds as String] as? [String: Any] ?? [:]
            let w = (bounds["Width"] as? NSNumber)?.doubleValue ?? 0
            let h = (bounds["Height"] as? NSNumber)?.doubleValue ?? 0
            let x = (bounds["X"] as? NSNumber)?.doubleValue ?? 0
            let y = (bounds["Y"] as? NSNumber)?.doubleValue ?? 0
            let layer = (info[kCGWindowLayer as String] as? NSNumber)?.intValue ?? 0
            let title = info[kCGWindowName as String] as? String ?? ""
            let ownerName = info[kCGWindowOwnerName as String] as? String ?? ""
            let windowId = (info[kCGWindowNumber as String] as? NSNumber)?.uint32Value ?? 0
            let onScreen = (info[kCGWindowIsOnscreen as String] as? NSNumber)?.boolValue ?? false

            if w < 1 || h < 1 { continue }
            windows.append(
                ProbeWindow(
                    windowId: windowId,
                    ownerPid: pid,
                    ownerName: ownerName,
                    title: title,
                    layer: layer,
                    x: x,
                    y: y,
                    width: w,
                    height: h,
                    isOnScreen: onScreen
                )
            )
        }
    }

    var displayCount: UInt32 = 0
    CGGetActiveDisplayList(0, nil, &displayCount)
    var displayIds = [CGDirectDisplayID](repeating: 0, count: Int(displayCount))
    CGGetActiveDisplayList(displayCount, &displayIds, &displayCount)
    let mainId = CGMainDisplayID()
    let displays = displayIds.map { id in
        ProbeDisplay(
            displayId: id,
            width: CGDisplayPixelsWide(id),
            height: CGDisplayPixelsHigh(id),
            isMain: id == mainId
        )
    }

    return ProbeResult(
        targetBundleId: targetBundleId,
        apps: apps,
        windows: windows,
        displays: displays,
        screenRecordingGranted: CGPreflightScreenCaptureAccess(),
        microphoneStatus: microphoneAuthString()
    )
}

// MARK: - 16kHz Mono Int16 WAV Writer

final class WavTrackWriter {
    private let fileURL: URL
    private let targetFormat: AVAudioFormat
    private var audioFile: AVAudioFile?
    private var converter: AVAudioConverter?
    private var sourceFormatKey: String = ""
    private(set) var framesWritten: Int64 = 0

    init(url: URL) throws {
        self.fileURL = url
        guard let fmt = AVAudioFormat(
            commonFormat: .pcmFormatInt16,
            sampleRate: 16000,
            channels: 1,
            interleaved: true
        ) else {
            throw NSError(domain: "MeetScribe", code: 10, userInfo: [NSLocalizedDescriptionKey: "Failed to build target WAV format"])
        }
        self.targetFormat = fmt
        self.audioFile = try AVAudioFile(
            forWriting: url,
            settings: fmt.settings,
            commonFormat: .pcmFormatInt16,
            interleaved: true
        )
    }

    func append(sampleBuffer: CMSampleBuffer) {
        guard let desc = CMSampleBufferGetFormatDescription(sampleBuffer),
              let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(desc) else {
            return
        }
        let numFrames = CMSampleBufferGetNumSamples(sampleBuffer)
        guard numFrames > 0 else { return }

        var asbd = asbdPtr.pointee
        let formatKey = "\(asbd.mSampleRate)-\(asbd.mChannelsPerFrame)-\(asbd.mFormatFlags)-\(asbd.mBytesPerFrame)"
        guard let srcFormat = AVAudioFormat(streamDescription: &asbd) else { return }

        if converter == nil || sourceFormatKey != formatKey {
            converter = AVAudioConverter(from: srcFormat, to: targetFormat)
            sourceFormatKey = formatKey
        }
        guard let converter = converter,
              let inputBuffer = AVAudioPCMBuffer(pcmFormat: srcFormat, frameCapacity: AVAudioFrameCount(numFrames)) else {
            return
        }
        inputBuffer.frameLength = AVAudioFrameCount(numFrames)

        let copyStatus = CMSampleBufferCopyPCMDataIntoAudioBufferList(
            sampleBuffer,
            at: 0,
            frameCount: Int32(numFrames),
            into: inputBuffer.mutableAudioBufferList
        )
        guard copyStatus == noErr else { return }

        let ratio = targetFormat.sampleRate / max(srcFormat.sampleRate, 1)
        let estimatedOut = AVAudioFrameCount(Double(numFrames) * ratio) + 64
        guard let outputBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: estimatedOut) else {
            return
        }

        var error: NSError?
        var provided = false
        let status = converter.convert(to: outputBuffer, error: &error) { _, outStatus in
            if provided {
                outStatus.pointee = .noDataNow
                return nil
            }
            provided = true
            outStatus.pointee = .haveData
            return inputBuffer
        }

        if status != .error && outputBuffer.frameLength > 0 {
            do {
                try audioFile?.write(from: outputBuffer)
                framesWritten += Int64(outputBuffer.frameLength)
            } catch {
                fputs("WARN: WAV write error (\(fileURL.lastPathComponent)): \(error.localizedDescription)\n", stderr)
            }
        }
    }

    func close() {
        audioFile = nil
        converter = nil
    }

    var durationSeconds: Double {
        return Double(framesWritten) / 16000.0
    }
}

// MARK: - ScreenCaptureKit Recorder

final class MeetingRecorder: NSObject, SCStreamOutput, SCStreamDelegate {
    private let config: RecordConfig
    private let queue = DispatchQueue(label: "com.huangzirun.meetscribe.capture")

    private var stream: SCStream?
    private var assetWriter: AVAssetWriter?
    private var videoInput: AVAssetWriterInput?
    private var audioInput: AVAssetWriterInput?
    private var sessionStarted = false
    private var sessionStartTime: CMTime = .invalid

    private var remoteWav: WavTrackWriter?
    private var micWav: WavTrackWriter?
    private var videoFramesWritten: Int64 = 0
    private var stopped = false
    private var stopError: String?
    private let startTime = Date()

    var onExternalStop: ((String?) -> Void)?

    init(config: RecordConfig) {
        self.config = config
        super.init()
    }

    func start() async throws {
        try FileManager.default.createDirectory(at: config.outputDir, withIntermediateDirectories: true)

        let remoteURL = config.outputDir.appendingPathComponent("remote.wav")
        remoteWav = try WavTrackWriter(url: remoteURL)

        var micActive = false
        if config.recordMic {
            if #available(macOS 15.0, *) {
                let auth = AVCaptureDevice.authorizationStatus(for: .audio)
                if auth == .notDetermined {
                    _ = await AVCaptureDevice.requestAccess(for: .audio)
                }
                if AVCaptureDevice.authorizationStatus(for: .audio) == .authorized {
                    let micURL = config.outputDir.appendingPathComponent("mic.wav")
                    micWav = try WavTrackWriter(url: micURL)
                    micActive = true
                } else {
                    fputs("WARN: 麦克风权限未授权，本次仅录制屏幕与系统音频。\n", stderr)
                }
            } else {
                fputs("WARN: 当前 macOS 低于 15.0，跳过原生 ScreenCaptureKit 麦克风捕获。\n", stderr)
            }
        }

        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
        guard let mainDisplay = content.displays.first(where: { $0.displayID == CGMainDisplayID() }) ?? content.displays.first else {
            throw NSError(domain: "MeetScribe", code: 1, userInfo: [NSLocalizedDescriptionKey: "未找到可用显示器"])
        }

        var filter: SCContentFilter
        var sourceWidth = mainDisplay.width
        var sourceHeight = mainDisplay.height
        var matchedWindowTitle = ""

        if config.mode == "window" {
            let candidates = content.windows.filter {
                $0.owningApplication?.bundleIdentifier == config.targetBundleId &&
                $0.frame.width >= 400 && $0.frame.height >= 300
            }.sorted { ($0.frame.width * $0.frame.height) > ($1.frame.width * $1.frame.height) }

            if let targetWindow = candidates.first {
                filter = SCContentFilter(desktopIndependentWindow: targetWindow)
                sourceWidth = max(Int(targetWindow.frame.width), 640)
                sourceHeight = max(Int(targetWindow.frame.height), 480)
                matchedWindowTitle = targetWindow.title ?? ""
            } else {
                fputs("WARN: 未找到目标窗口，回退为主显示器录制。\n", stderr)
                filter = SCContentFilter(display: mainDisplay, excludingWindows: [])
            }
        } else if config.targetAppAudioOnly,
                  let targetApp = content.applications.first(where: { $0.bundleIdentifier == config.targetBundleId }) {
            filter = SCContentFilter(display: mainDisplay, including: [targetApp], exceptingWindows: [])
        } else {
            filter = SCContentFilter(display: mainDisplay, excludingWindows: [])
        }

        let scale = min(1.0, Double(config.maxWidth) / Double(max(sourceWidth, 1)))
        let outWidth = max(2, (Int(Double(sourceWidth) * scale) / 2) * 2)
        let outHeight = max(2, (Int(Double(sourceHeight) * scale) / 2) * 2)

        let scConfig = SCStreamConfiguration()
        if config.recordVideo {
            scConfig.width = outWidth
            scConfig.height = outHeight
            scConfig.minimumFrameInterval = CMTime(value: 1, timescale: CMTimeScale(max(1, config.fps)))
            scConfig.pixelFormat = kCVPixelFormatType_32BGRA
            scConfig.showsCursor = true
            scConfig.queueDepth = 5
        } else {
            // ScreenCaptureKit requires non-zero dimensions even for audio-only sessions.
            scConfig.width = 2
            scConfig.height = 2
            scConfig.minimumFrameInterval = CMTime(value: 1, timescale: 1)
        }
        scConfig.capturesAudio = true
        scConfig.excludesCurrentProcessAudio = true
        scConfig.sampleRate = 48000
        scConfig.channelCount = 2

        if #available(macOS 15.0, *), micActive {
            scConfig.captureMicrophone = true
        }

        if config.recordVideo {
            let videoURL = config.outputDir.appendingPathComponent("meeting.mp4")
            try? FileManager.default.removeItem(at: videoURL)
            let writer = try AVAssetWriter(outputURL: videoURL, fileType: .mp4)

            let videoSettings: [String: Any] = [
                AVVideoCodecKey: AVVideoCodecType.h264,
                AVVideoWidthKey: outWidth,
                AVVideoHeightKey: outHeight,
                AVVideoCompressionPropertiesKey: [
                    AVVideoAverageBitRateKey: config.bitrate,
                    AVVideoMaxKeyFrameIntervalKey: max(1, config.fps) * 2,
                    AVVideoExpectedSourceFrameRateKey: max(1, config.fps),
                    AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
                ],
            ]
            let vInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
            vInput.expectsMediaDataInRealTime = true
            if writer.canAdd(vInput) { writer.add(vInput) }

            let audioSettings: [String: Any] = [
                AVFormatIDKey: kAudioFormatMPEG4AAC,
                AVSampleRateKey: 48000,
                AVNumberOfChannelsKey: 2,
                AVEncoderBitRateKey: 128_000,
            ]
            let aInput = AVAssetWriterInput(mediaType: .audio, outputSettings: audioSettings)
            aInput.expectsMediaDataInRealTime = true
            if writer.canAdd(aInput) { writer.add(aInput) }

            guard writer.startWriting() else {
                throw writer.error ?? NSError(domain: "MeetScribe", code: 2, userInfo: [NSLocalizedDescriptionKey: "AVAssetWriter 启动失败"])
            }
            self.assetWriter = writer
            self.videoInput = vInput
            self.audioInput = aInput
        }

        let scStream = SCStream(filter: filter, configuration: scConfig, delegate: self)
        if config.recordVideo {
            try scStream.addStreamOutput(self, type: .screen, sampleHandlerQueue: queue)
        }
        try scStream.addStreamOutput(self, type: .audio, sampleHandlerQueue: queue)
        if #available(macOS 15.0, *), micActive {
            try scStream.addStreamOutput(self, type: .microphone, sampleHandlerQueue: queue)
        }

        self.stream = scStream
        try await scStream.startCapture()

        emitEvent([
            "event": "started",
            "output_dir": config.outputDir.path,
            "mode": config.mode,
            "video": config.recordVideo,
            "mic": micActive,
            "width": config.recordVideo ? outWidth : 0,
            "height": config.recordVideo ? outHeight : 0,
            "fps": config.recordVideo ? config.fps : 0,
            "window_title": matchedWindowTitle,
        ])
    }

    func stop() async {
        let alreadyStopped = queue.sync { () -> Bool in
            if stopped { return true }
            stopped = true
            return false
        }
        if alreadyStopped { return }

        if let scStream = stream {
            do {
                try await scStream.stopCapture()
            } catch {
                fputs("WARN: stopCapture error: \(error.localizedDescription)\n", stderr)
            }
            stream = nil
        }

        let writerToFinish: AVAssetWriter? = queue.sync {
            videoInput?.markAsFinished()
            audioInput?.markAsFinished()
            remoteWav?.close()
            micWav?.close()
            return assetWriter
        }

        if let writer = writerToFinish {
            if sessionStarted {
                await withCheckedContinuation { continuation in
                    writer.finishWriting {
                        continuation.resume()
                    }
                }
            } else {
                writer.cancelWriting()
            }
        }

        let elapsed = Date().timeIntervalSince(startTime)
        emitEvent([
            "event": "stopped",
            "output_dir": config.outputDir.path,
            "elapsed_s": (elapsed * 10).rounded() / 10,
            "video_frames": videoFramesWritten,
            "remote_audio_s": ((remoteWav?.durationSeconds ?? 0) * 10).rounded() / 10,
            "mic_audio_s": ((micWav?.durationSeconds ?? 0) * 10).rounded() / 10,
            "error": stopError ?? "",
        ])
    }

    // MARK: - SCStreamOutput

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard sampleBuffer.isValid, CMSampleBufferDataIsReady(sampleBuffer), !stopped else { return }

        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        switch type {
        case .screen:
            guard let attachments = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, createIfNecessary: false) as? [[SCStreamFrameInfo: Any]],
                  let statusRaw = attachments.first?[.status] as? Int,
                  let status = SCFrameStatus(rawValue: statusRaw),
                  status == .complete else {
                return
            }
            guard let writer = assetWriter, let vInput = videoInput else { return }
            if !sessionStarted {
                writer.startSession(atSourceTime: pts)
                sessionStarted = true
                sessionStartTime = pts
            }
            if pts >= sessionStartTime && vInput.isReadyForMoreMediaData {
                if vInput.append(sampleBuffer) {
                    videoFramesWritten += 1
                }
            }

        case .audio:
            remoteWav?.append(sampleBuffer: sampleBuffer)
            if let writer = assetWriter, let aInput = audioInput {
                if !sessionStarted {
                    writer.startSession(atSourceTime: pts)
                    sessionStarted = true
                    sessionStartTime = pts
                }
                if pts >= sessionStartTime && aInput.isReadyForMoreMediaData {
                    aInput.append(sampleBuffer)
                }
            }

        case .microphone:
            micWav?.append(sampleBuffer: sampleBuffer)

        @unknown default:
            break
        }
    }

    // MARK: - SCStreamDelegate

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        queue.sync {
            stopError = error.localizedDescription
        }
        onExternalStop?(error.localizedDescription)
    }
}

// MARK: - Entry Point

func printUsage() {
    print("""
    MeetScribeRecorder — 原生 macOS ScreenCaptureKit 录屏与双轨录音工具

    用法:
      MeetScribeRecorder probe [--bundle-id com.tencent.meeting]
      MeetScribeRecorder permissions [--request]
      MeetScribeRecorder record --output-dir <DIR> [选项]

    record 选项:
      --target-bundle-id <ID>   默认 com.tencent.meeting
      --mode display|window     默认 display
      --fps <N>                 默认 10
      --max-width <PX>          默认 1920
      --bitrate <BPS>           默认 2500000
      --duration <SECONDS>      0 表示持续录制直到 SIGINT/SIGTERM（默认 0）
      --no-mic                  不录制麦克风音轨
      --no-video                不录制视频（仅双轨 WAV）
      --target-app-audio-only   仅录制目标应用系统音
    """)
}

let (command, opts, flags) = parseArgs()

switch command {
case "help", "-h", "--help":
    printUsage()

case "probe":
    let bundleId = opts["bundle-id"] ?? "com.tencent.meeting"
    printJSON(probeEnvironment(targetBundleId: bundleId))

case "permissions":
    if flags.contains("request") {
        _ = CGRequestScreenCaptureAccess()
        let sem = DispatchSemaphore(value: 0)
        AVCaptureDevice.requestAccess(for: .audio) { _ in sem.signal() }
        sem.wait()
    }
    let result: [String: String] = [
        "screen_recording": CGPreflightScreenCaptureAccess() ? "authorized" : "not_authorized",
        "microphone": microphoneAuthString(),
    ]
    printJSON(result)

case "record":
    guard let outDirStr = opts["output-dir"], !outDirStr.isEmpty else {
        fail("缺少 --output-dir 参数")
    }
    var cfg = RecordConfig(outputDir: URL(fileURLWithPath: outDirStr))
    if let v = opts["target-bundle-id"] { cfg.targetBundleId = v }
    if let v = opts["mode"] { cfg.mode = v }
    if let v = opts["fps"], let n = Int(v) { cfg.fps = n }
    if let v = opts["max-width"], let n = Int(v) { cfg.maxWidth = n }
    if let v = opts["bitrate"], let n = Int(v) { cfg.bitrate = n }
    if let v = opts["duration"], let d = Double(v) { cfg.durationSeconds = d }
    if flags.contains("no-mic") { cfg.recordMic = false }
    if flags.contains("no-video") { cfg.recordVideo = false }
    if flags.contains("target-app-audio-only") { cfg.targetAppAudioOnly = true }

    let recorder = MeetingRecorder(config: cfg)
    let stopSem = DispatchSemaphore(value: 0)
    var stopSignaled = false
    let stopLock = NSLock()

    func triggerStop() {
        stopLock.lock()
        if !stopSignaled {
            stopSignaled = true
            stopSem.signal()
        }
        stopLock.unlock()
    }

    recorder.onExternalStop = { err in
        if let err = err { fputs("WARN: stream stopped unexpectedly: \(err)\n", stderr) }
        triggerStop()
    }

    signal(SIGINT, SIG_IGN)
    signal(SIGTERM, SIG_IGN)
    let sigintSrc = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global())
    sigintSrc.setEventHandler { triggerStop() }
    sigintSrc.resume()
    let sigtermSrc = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global())
    sigtermSrc.setEventHandler { triggerStop() }
    sigtermSrc.resume()

    if cfg.durationSeconds > 0 {
        DispatchQueue.global().asyncAfter(deadline: .now() + cfg.durationSeconds) {
            triggerStop()
        }
    }

    let startSem = DispatchSemaphore(value: 0)
    var startFailure: Error?
    Task {
        do {
            try await recorder.start()
        } catch {
            startFailure = error
        }
        startSem.signal()
    }
    startSem.wait()

    if let err = startFailure {
        fail("启动录制失败: \(err.localizedDescription)")
    }

    stopSem.wait()

    let finishSem = DispatchSemaphore(value: 0)
    Task {
        await recorder.stop()
        finishSem.signal()
    }
    finishSem.wait()

default:
    fputs("未知命令: \(command)\n", stderr)
    printUsage()
    exit(2)
}
