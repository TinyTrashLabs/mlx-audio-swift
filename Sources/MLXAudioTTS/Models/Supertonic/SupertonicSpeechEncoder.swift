// Speech -> SuperTonic latent, for fitting voice styles to a recording.
//
// Supertone never released its latent encoder. These weights come from the community
// rebuild (hf.co/fdemelo/open-supertonic2-pytorch, BigScience Open RAIL-M), exported by
// gloam-voice-studio/scripts/supertonic-voice-encoder/export.py. It was made for SuperTonic 2; SuperTonic 3
// latents match it closely (R2 0.90-0.96 on preset speech).
//
// The encoder needs content above 12 kHz and returns noise without it, so recordings that
// stop at 12 or 16 kHz get their top band rebuilt first (`rebuildTopBand`).

import Foundation
import MLX

final class SupertonicSpeechEncoder {
    static let sampleRate = 44100
    static let nFFT = 2048
    static let hop = 512
    static let latentChannels = 24
    static let chunk = 6

    let melBasis: MLXArray  // [228,1025]
    let window: MLXArray
    let convW: MLXArray, convB: MLXArray
    let bnMean: MLXArray, bnVar: MLXArray, bnW: MLXArray, bnB: MLXArray
    let blocks: SupertonicConvNeXtStack
    let linW: MLXArray, linB: MLXArray
    let lnW: MLXArray, lnB: MLXArray
    let topBand: [Int: MLXArray]

    init(_ w: [String: MLXArray]) throws {
        melBasis = try w.req("mel_basis")
        convW = try w.req("conv.weight")
        convB = try w.req("conv.bias")
        bnMean = try w.req("norm.running_mean")
        bnVar = try w.req("norm.running_var")
        bnW = try w.req("norm.weight")
        bnB = try w.req("norm.bias")
        blocks = try SupertonicConvNeXtStack(w, "cn_layers", 10)
        linW = try w.req("linear_layer.weight")
        linB = try w.req("linear_layer.bias")
        lnW = try w.req("final_layer_norm.weight")
        lnB = try w.req("final_layer_norm.bias")
        topBand = [12000: try w.req("topend.12000"), 16000: try w.req("topend.16000")]
        let n = Self.nFFT
        window = MLXArray((0 ..< n).map { Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(n))) })
    }

    static func fromSafetensors(_ url: URL) throws -> SupertonicSpeechEncoder {
        try SupertonicSpeechEncoder(try loadArrays(url: url))
    }

    // MARK: - Encoding

    /// 44.1 kHz mono -> latent [1,144,L], the space SuperTonic's vector field works in.
    func encode(_ samples: [Float]) -> MLXArray {
        let mel = logMel(Self.normalized(samples).map { min(1, max(-1, $0)) })
        let x = network(mel.transposed().expandedDimensions(axis: 0))[0]  // [T,24]
        let t = x.dim(0)
        let extra = (Self.chunk - t % Self.chunk) % Self.chunk
        let full = extra > 0 ? padded(x, widths: [.init((0, extra)), .init(0)]) : x
        // [T,24] -> [24,L,6] -> [24,6,L] -> [144,L]
        return full.transposed().reshaped([Self.latentChannels, -1, Self.chunk])
            .transposed(0, 2, 1).reshaped([1, Self.latentChannels * Self.chunk, -1])
    }

    /// [228,T] natural-log mel of already-normalized audio.
    func logMel(_ samples: [Float]) -> MLXArray {
        let pad = (Self.nFFT - Self.hop) / 2
        let n = samples.count
        precondition(n > pad, "clip shorter than one analysis window")
        // reflect padding, without repeating the edge sample
        let left = (0 ..< pad).map { samples[pad - $0] }
        let right = (0 ..< pad).map { samples[n - 2 - $0] }
        let spectrum = MLXFFT.rfft(frames(left + samples + right) * window, axis: -1)
        return log(maximum(matmul(melBasis, abs(spectrum).transposed()), 1e-5))
    }

    /// mel [1,T,228] -> latent [1,T,24].
    private func network(_ mel: MLXArray) -> MLXArray {
        var x = conv1d(supertonicEdgePad(mel, left: 3, right: 3), convW) + convB
        x = (x - bnMean) * rsqrt(bnVar + 1e-6) * bnW + bnB
        x = matmul(blocks(x), linW.transposed()) + linB
        return supertonicLayerNorm(x, lnW, lnB)
    }

    private func frames(_ x: [Float]) -> MLXArray {
        let count = 1 + (x.count - Self.nFFT) / Self.hop
        return asStrided(MLXArray(x), [count, Self.nFFT], strides: [Self.hop, 1])
    }

    static func normalized(_ x: [Float]) -> [Float] {
        let rms = sqrt(x.reduce(Float(0)) { $0 + $1 * $1 } / Float(max(1, x.count)))
        guard rms > 0 else { return x }
        return x.map { $0 * (0.1 / rms) }
    }

    // MARK: - Top band

    /// Where the recording's content stops: 12000 or 16000, or nil when it runs full band.
    func bandLimit(_ samples: [Float]) -> Int? {
        guard samples.count > Self.nFFT else { return nil }
        let power = abs(MLXFFT.rfft(frames(samples) * window, axis: -1)).square().mean(axis: 0).asArray(Float.self)
        func level(_ lo: Double, _ hi: Double) -> Double {
            let bin = Double(Self.nFFT) / Double(Self.sampleRate)
            let slice = power[Int(lo * bin) ..< Int(hi * bin)]
            return 10 * log10(Double(slice.reduce(0, +)) / Double(slice.count) + 1e-20)
        }
        if level(9000, 11000) - level(12800, 15000) > 25 { return 12000 }
        if level(12500, 15000) - level(17000, 20000) > 25 { return 16000 }
        return nil
    }

    static func grid(_ cut: Int) -> (top: Int, low: [Int], high: [Int]) {
        let k = Int(Double(cut) * 0.945 / Double(sampleRate) * Double(nFFT))
        func edges(_ a: Int, _ b: Int, _ n: Int) -> [Int] {
            (0 ..< n).map { Int(Double(a) + Double(b - a) * Double($0) / Double(n - 1)) }
        }
        return (k, edges(0, k, 41), edges(k, nFFT / 2 + 1, cut < 14000 ? 17 : 9))
    }

    /// Fill everything above `cut` Hz: level predicted from the low band, detail copied up from
    /// below it. The result is at the encoder's working level (0.1 RMS).
    func rebuildTopBand(_ samples: [Float], cut: Int, seed: UInt64 = 0) -> [Float] {
        guard let weights = topBand[cut], samples.count > Self.nFFT else { return samples }
        let (top, low, high) = Self.grid(cut)
        let bins = Self.nFFT / 2 + 1
        let half = [Float](repeating: 0, count: Self.nFFT / 2)
        let spectrum = MLXFFT.rfft(frames(half + Self.normalized(samples) + half) * window, axis: -1)  // [T,bins]
        let power = abs(spectrum).square()
        func bands(_ p: MLXArray, _ e: [Int]) -> MLXArray {
            stacked(zip(e, e.dropFirst()).map { p[0..., $0 ..< $1].mean(axis: 1) })  // [bands,T]
        }
        let x = log(bands(power, low) + 1e-9)
        let t = x.dim(1)
        func rolled(_ by: Int) -> MLXArray {
            take(x, MLXArray((0 ..< t).map { Int32((($0 - by) % t + t) % t) }), axis: 1)
        }
        let features = concatenated([x, rolled(1), rolled(-1), MLXArray.ones([1, t])], axis: 0)
        let target = exp(matmul(weights, features))  // [high bands,T]

        let width = top / 2
        let source = spectrum[0..., (top - width) ..< top]
        var parts = [spectrum[0..., 0 ..< top]]
        var key = MLXRandom.key(seed)
        var at = top
        while at < bins {
            let n = min(width, bins - at)
            let (next, use) = MLXRandom.split(key: key)
            key = next
            let phase = MLXRandom.uniform(low: Float(0), high: Float(2 * Double.pi), [t, n], key: use)
            let turn = cos(phase) + sin(phase).asImaginary()
            parts.append(source[0..., 0 ..< n] * turn)
            at += n
        }
        let copied = concatenated(parts, axis: 1)
        let have = bands(abs(copied).square(), high)
        let gain = sqrt(target / (have + 1e-9))
        var scaled = [copied[0..., 0 ..< top]]
        for (i, (a, b)) in zip(high, high.dropFirst()).enumerated() {
            scaled.append(copied[0..., a ..< b] * gain[i].expandedDimensions(axis: 1))
        }
        let out = (MLXFFT.irfft(concatenated(scaled, axis: 1), n: Self.nFFT, axis: -1) * window)
        return overlapAdd(out, length: samples.count)
    }

    private func overlapAdd(_ frames: MLXArray, length: Int) -> [Float] {
        let n = Self.nFFT
        let flat = frames.asArray(Float.self)
        let win = window.asArray(Float.self)
        let count = frames.dim(0)
        var sum = [Float](repeating: 0, count: n + (count - 1) * Self.hop)
        var weight = sum
        for f in 0 ..< count {
            for i in 0 ..< n {
                sum[f * Self.hop + i] += flat[f * n + i]
                weight[f * Self.hop + i] += win[i] * win[i]
            }
        }
        return (0 ..< length).map { i in
            let j = i + n / 2
            return j < sum.count && weight[j] > 1e-8 ? sum[j] / weight[j] : 0
        }
    }
}
