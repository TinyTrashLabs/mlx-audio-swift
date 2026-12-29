// Voice fitting. The encoder parity fixture was dumped from the PyTorch encoder; the weights come
// from gloam-voice-studio/scripts/supertonic-voice-encoder/export.py. Set SUPERTONIC_MODEL_DIR and
// SUPERTONIC_ENCODER (the speech_encoder.safetensors path), or the weight-dependent tests skip.
// The full fit takes minutes, so it also needs SUPERTONIC_FIT_CLIPS: a folder of NAME.wav + NAME.txt
// pairs. It writes style.json (and spoken samples) to SUPERTONIC_FIT_OUT.

import Foundation
import MLX
import MLXAudioCore
import XCTest

@testable import MLXAudioTTS

final class SupertonicVoiceFitTests: XCTestCase {
    private let env = ProcessInfo.processInfo.environment

    override class func setUp() {
        super.setUp()
        setenv("MLX_ENABLE_TF32", "0", 1)
    }

    private func encoderURL() throws -> URL {
        guard let p = env["SUPERTONIC_ENCODER"] else { throw XCTSkip("set SUPERTONIC_ENCODER") }
        return URL(fileURLWithPath: p)
    }

    private func fixture() throws -> [String: MLXArray] {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/supertonic/encoder.safetensors")
        return try loadArrays(url: url)
    }

    func testStyleFileHasTheShapeTheModelReads() throws {
        let style = SupertonicFittedStyle(
            ttl: (0 ..< 12800).map(Float.init), dp: (0 ..< 128).map(Float.init), nearestPreset: "M1")
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: style.jsonData()) as? [String: Any])
        let ttl = try XCTUnwrap(json["style_ttl"] as? [String: Any])
        XCTAssertEqual(ttl["dims"] as? [Int], [1, 50, 256])
        let rows = try XCTUnwrap((ttl["data"] as? [[[Double]]])?.first)
        XCTAssertEqual(rows.count, 50)
        XCTAssertEqual(rows[1][0], 256)
        XCTAssertEqual((json["style_dp"] as? [String: Any])?["dims"] as? [Int], [1, 8, 16])
    }

    func testBandGridMatchesTheExporter() {
        let g = SupertonicSpeechEncoder.grid(12000)
        XCTAssertEqual(g.top, 526)
        XCTAssertEqual(g.low.count, 41)
        XCTAssertEqual(g.high.count, 17)
        XCTAssertEqual(g.high.last, 1025)
        XCTAssertEqual(SupertonicSpeechEncoder.grid(16000).high.count, 9)
    }

    func testEncoderMatchesPyTorch() throws {
        let encoder = try SupertonicSpeechEncoder.fromSafetensors(encoderURL())
        let fx = try fixture()
        let wav = fx["wav"]!.asArray(Float.self)
        let mel = encoder.logMel(SupertonicSpeechEncoder.normalized(wav).map { min(1, max(-1, $0)) })
        XCTAssertEqual(mel.shape, fx["mel"]!.shape)
        XCTAssertLessThan(abs(mel - fx["mel"]!).mean().item(Float.self), 1e-3)
        let z = encoder.encode(wav)[0]
        XCTAssertEqual(z.shape, fx["latent"]!.shape)
        let error = abs(z - fx["latent"]!).mean().item(Float.self)
        print("[parity] speech encoder mean-abs-err \(error)")
        XCTAssertLessThan(error, 5e-3)
    }

    func testTopBandIsRebuiltOnlyWhenMissing() throws {
        let encoder = try SupertonicSpeechEncoder.fromSafetensors(encoderURL())
        let wav = try fixture()["wav"]!.asArray(Float.self)  // a 24 kHz source
        XCTAssertEqual(encoder.bandLimit(wav), 12000)
        let full = encoder.rebuildTopBand(wav, cut: 12000)
        XCTAssertEqual(full.count, wav.count)
        XCTAssertNil(encoder.bandLimit(full))
        XCTAssertTrue(full.allSatisfy(\.isFinite))
    }

    func testFitsAVoice() async throws {
        guard let model = env["SUPERTONIC_MODEL_DIR"], let clips = env["SUPERTONIC_FIT_CLIPS"],
              let out = env["SUPERTONIC_FIT_OUT"] else { throw XCTSkip("set SUPERTONIC_FIT_CLIPS and SUPERTONIC_FIT_OUT") }
        let tts = try await SupertonicModel.fromModelDirectory(URL(fileURLWithPath: model))
        let fitter = try SupertonicVoiceFitter(model: tts, encoderURL: encoderURL())
        let files = try FileManager.default.contentsOfDirectory(at: URL(fileURLWithPath: clips), includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "wav" }.sorted { $0.path < $1.path }
        let input = try files.map { url in
            let (_, audio) = try loadAudioArray(from: url, sampleRate: 44100)
            let text = try String(contentsOf: url.deletingPathExtension().appendingPathExtension("txt"), encoding: .utf8)
            return SupertonicVoiceFitter.Clip(samples: audio.asArray(Float.self), text: text.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        let begun = Date()
        var last = SupertonicVoiceFitter.Stage.listening
        let style = try fitter.fit(clips: input) { stage, _ in
            if stage != last { print("[fit] \(last) done at \(Int(-begun.timeIntervalSinceNow)) s"); last = stage }
        }
        print("[fit] \(input.count) clips, \(Int(-begun.timeIntervalSinceNow)) s, from \(style.nearestPreset), peak \(Memory.peakMemory >> 20) MB")
        let dir = URL(fileURLWithPath: out)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try style.jsonData().write(to: dir.appendingPathComponent("style.json"))
        for (a, n) in [(style.ttl, 256), (style.dp, 16)] {
            for r in stride(from: 0, to: a.count, by: n) {
                XCTAssertEqual(a[r ..< (r + n)].reduce(0) { $0 + $1 * $1 }, 1, accuracy: 1e-3)
            }
        }
    }
}
