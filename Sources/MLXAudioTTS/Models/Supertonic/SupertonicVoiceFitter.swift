// Fits a SuperTonic 3 voice style to a recording, on device.
//
// A voice is two small tables (style_ttl [1,50,256], style_dp [1,8,16]); the model itself is
// never changed. The recording is turned into latents and the style is found with SuperTonic's
// own flow-matching loss, in four steps:
//   1. tempo:   style_dp, so predicted durations match the clips
//   2. mixture: each style row as a blend of the ten presets (keeps the voice clean)
//   3. polish:  free the rows, held close to the blend (brings in the likeness)
//   4. settle:  playback uses guidance 4, which exaggerates a style; adjust it so that its
//               guidance-4 output equals the polished style's gentler guidance-3 output

import Foundation
import MLX

/// A finished voice, in the style-file format `SupertonicModel` reads.
public struct SupertonicFittedStyle: Sendable {
    public let ttl: [Float]  // 50 x 256
    public let dp: [Float]  // 8 x 16
    /// The preset the voice started from.
    public let nearestPreset: String

    public func jsonData() throws -> Data {
        func table(_ v: [Float], _ rows: Int, _ cols: Int) -> [String: Any] {
            let data = (0 ..< rows).map { r in v[(r * cols) ..< ((r + 1) * cols)].map { Double($0) } }
            return ["data": [data], "dims": [1, rows, cols], "type": "float32"]
        }
        return try JSONSerialization.data(withJSONObject: [
            "style_ttl": table(ttl, 50, 256),
            "style_dp": table(dp, 8, 16),
            "metadata": ["method": "flow-matching fit, supertonic-3", "init": nearestPreset],
        ], options: [.sortedKeys])
    }
}

public final class SupertonicVoiceFitter {
    /// One stretch of speech and exactly what it says.
    public struct Clip: Sendable {
        public let samples: [Float]  // 44.1 kHz mono
        public let text: String
        public init(samples: [Float], text: String) {
            self.samples = samples
            self.text = text
        }
    }

    public enum Stage: String, Sendable, CaseIterable {
        case listening, tempo, mixture, polish, settle
    }

    public struct Options: Sendable {
        public var tempoSteps = 200
        public var mixtureSteps = 80
        public var polishSteps = 200
        public var settleSteps = 80
        /// Pull toward the preset blend while polishing. Lower is closer to the recording and rougher.
        public var hold: Float = 0.03
        public var seed: UInt64 = 0
        public init() {}
    }

    public static let sampleRate = SupertonicSpeechEncoder.sampleRate

    struct Item {
        let latent: MLXArray  // [1,144,L]
        let ids: MLXArray
        let mask: MLXArray
        let seconds: Float
    }

    private let model: SupertonicModel
    private let encoder: SupertonicSpeechEncoder

    public init(model: SupertonicModel, encoderURL: URL) throws {
        self.model = model
        encoder = try .fromSafetensors(encoderURL)
    }

    /// Blocking and GPU-heavy: call it off the main actor. `progress` gets the stage and how far
    /// through it is (0...1). Throws `CancellationError` when the surrounding task is cancelled.
    public func fit(
        clips: [Clip], language: String = "en", options: Options = Options(),
        progress: (Stage, Double) -> Void = { _, _ in }
    ) throws -> SupertonicFittedStyle {
        let items = try prepare(clips, language: language, seed: options.seed, progress: progress)
        var presets = [(name: String, ttl: MLXArray, dp: MLXArray)]()
        for name in SupertonicModel.presetVoices {
            let s = try model.voiceStyle(name)
            presets.append((name, Self.unit(s.ttl), Self.unit(s.dp)))
        }

        // Start from the preset that already explains the recording best.
        let probe = Array(items.sorted { $0.seconds > $1.seconds }.prefix(3))
        var losses = [Float]()
        for p in presets {
            try Task.checkCancellation()
            losses.append(probe.map { flowLoss(p.ttl, $0, key: MLXRandom.key(999), n: 12).item(Float.self) }.reduce(0, +))
        }
        let best = losses.indices.min { losses[$0] < losses[$1] }!

        let dp = try fitTempo(items, from: presets[best].dp, steps: options.tempoSteps) { progress(.tempo, $0) }
        let mixed = try fitMixture(items, presets: presets.map(\.ttl), best: best, options) { progress(.mixture, $0) }
        let polished = try polish(items, from: mixed, options) { progress(.polish, $0) }
        let ttl = try settle(items, from: polished, options) { progress(.settle, $0) }
        guard all(isFinite(ttl)).item(Bool.self), all(isFinite(dp)).item(Bool.self) else {
            throw SupertonicError.invalidInput("the fit did not converge")
        }
        return SupertonicFittedStyle(
            ttl: ttl.asArray(Float.self), dp: dp.asArray(Float.self), nearestPreset: presets[best].name)
    }

    // MARK: - Data

    func prepare(
        _ clips: [Clip], language: String, seed: UInt64, progress: (Stage, Double) -> Void
    ) throws -> [Item] {
        guard !clips.isEmpty else { throw SupertonicError.invalidInput("no speech to fit a voice to") }
        let limit = encoder.bandLimit(clips.flatMap(\.samples))
        let rate = Float(Self.sampleRate)
        return try clips.enumerated().map { i, clip in
            try Task.checkCancellation()
            guard clip.samples.count > SupertonicSpeechEncoder.nFFT else {
                throw SupertonicError.invalidInput("a clip is too short")
            }
            var y = limit.map { encoder.rebuildTopBand(clip.samples, cut: $0, seed: seed &+ UInt64(i)) } ?? clip.samples
            y = SupertonicSpeechEncoder.normalized(y)
            let fade = Self.sampleRate / 100
            for j in 0 ..< min(fade, y.count / 2) {
                y[j] *= Float(j) / Float(fade)
                y[y.count - 1 - j] *= Float(j) / Float(fade)
            }
            // The presets' own quiet edges: without them a voice runs into the engine's cut and
            // loses the ends of its lines. The faint noise keeps log-mel off its floor.
            y = [Float](repeating: 0, count: Int(0.35 * rate)) + y + [Float](repeating: 0, count: Int(0.45 * rate))
            let noise = MLXRandom.normal([y.count], key: MLXRandom.key(seed &+ 7000 &+ UInt64(i))).asArray(Float.self)
            for j in y.indices { y[j] += noise[j] * 1e-5 }

            let latent = encoder.encode(y)
            eval(latent)
            let ids = try model.frontend.encode(clip.text, lang: language)
            guard !ids.isEmpty else { throw SupertonicError.invalidInput("a clip has no words") }
            progress(.listening, Double(i + 1) / Double(clips.count))
            return Item(
                latent: latent, ids: MLXArray(ids.map { Int32($0) }).reshaped([1, ids.count]),
                mask: MLXArray.ones([1, 1, ids.count]), seconds: Float(y.count) / rate)
        }
    }

    // MARK: - Loss

    static func unit(_ a: MLXArray) -> MLXArray {
        a / sqrt(a.square().sum(axis: -1, keepDims: true))
    }

    private func velocity(_ ttl: MLXArray, _ x: MLXArray, _ item: Item, t: MLXArray, guidance: Float?) -> MLXArray {
        let n = x.dim(0)
        let e = model.textEncoder(item.ids, styleTtl: ttl, textMask: item.mask)
        let text = broadcast(e, to: [n, e.dim(1), e.dim(2)])
        let style = broadcast(ttl, to: [n, 50, 256])
        let latentMask = MLXArray.ones([n, 1, x.dim(2)])
        let textMask = broadcast(item.mask, to: [n, 1, item.mask.dim(2)])
        guard let guidance else {
            return model.vectorField.velocity(
                x, textEmb: text, styleTtl: style, latentMask: latentMask, textMask: textMask, t: t)
        }
        return model.vectorField.velocityCFG(
            x, textEmb: text, styleTtl: style, latentMask: latentMask, textMask: textMask, t: t, cfgScale: guidance)
    }

    /// SuperTonic's training loss for one clip: `n` noise levels spread over [0,1).
    func flowLoss(_ ttl: MLXArray, _ item: Item, key: MLXArray, n: Int) -> MLXArray {
        let (a, b) = MLXRandom.split(key: key)
        let noise = MLXRandom.normal([n, 144, item.latent.dim(2)], key: a)
        let t = (MLXArray((0 ..< n).map { Float($0) }) + MLXRandom.uniform(low: Float(0), high: Float(1), [n], key: b)) / Float(n)
        return flowLoss(ttl, item, noise: noise, t: t)
    }

    func flowLoss(_ ttl: MLXArray, _ item: Item, noise: MLXArray, t: MLXArray) -> MLXArray {
        let tt = t.reshaped([-1, 1, 1])
        let v = velocity(ttl, (1 - tt) * noise + tt * item.latent, item, t: t, guidance: nil)
        return abs(v - (item.latent - noise)).mean()
    }

    // MARK: - Steps

    /// Adam without bias correction (MLX's default) on one array, with cosine decay.
    private func descend(
        _ start: MLXArray, steps: Int, rate: Float, floor: Float,
        progress: (Double) -> Void, after: (MLXArray) -> Void = { _ in },
        loss: @escaping (Int, MLXArray) -> MLXArray
    ) throws -> MLXArray {
        var p = start
        var m = MLXArray.zeros(like: start)
        var v = MLXArray.zeros(like: start)
        for i in 0 ..< steps {
            try Task.checkCancellation()
            let g = grad { (q: MLXArray) in loss(i, q) }(p)
            let lr = floor + 0.5 * (rate - floor) * (1 + cos(Float.pi * Float(i) / Float(steps)))
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g.square()
            p = p - lr * m / (sqrt(v) + 1e-8)
            eval(p, m, v)
            after(p)
            progress(Double(i + 1) / Double(steps))
        }
        return p
    }

    private func fitTempo(
        _ items: [Item], from start: MLXArray, steps: Int, progress: (Double) -> Void
    ) throws -> MLXArray {
        let predictor = model.durationPredictor
        let p = try descend(start, steps: steps, rate: 5e-3, floor: 5e-3, progress: progress) { _, q in
            let d = Self.unit(q)
            var e = MLXArray(Float(0))
            for item in items {
                e = e + log(predictor(item.ids, styleDp: d, textMask: item.mask)[0] / item.seconds).square()
            }
            return e / Float(items.count) + 0.02 * (d - start).square().sum()
        }
        return Self.unit(p)
    }

    private func fitMixture(
        _ items: [Item], presets: [MLXArray], best: Int, _ o: Options, progress: (Double) -> Void
    ) throws -> MLXArray {
        let bank = concatenated(presets, axis: 0)  // [10,50,256]
        func style(_ w: MLXArray) -> MLXArray {
            Self.unit((w.expandedDimensions(axis: 2) * bank).sum(axis: 0, keepDims: true))
        }
        let start = MLXArray(presets.indices.flatMap { i in
            [Float](repeating: i == best ? 0.595 : 0.045, count: 50)
        }).reshaped([presets.count, 50])
        let w = try descend(start, steps: o.mixtureSteps, rate: 0.03, floor: 0.1 * 0.03, progress: progress) { i, q in
            self.flowLoss(style(q), items[i % items.count], key: MLXRandom.key(o.seed &+ UInt64(i)), n: 8)
        }
        let s = style(w)
        eval(s)
        return s
    }

    private func polish(
        _ items: [Item], from start: MLXArray, _ o: Options, progress: (Double) -> Void
    ) throws -> MLXArray {
        var average = start
        _ = try descend(
            start, steps: o.polishSteps, rate: 2e-3, floor: 4e-5, progress: progress,
            after: { average = 0.96 * average + 0.04 * Self.unit($0); eval(average) }
        ) { i, q in
            let s = Self.unit(q)
            return self.flowLoss(s, items[i % items.count], key: MLXRandom.key(o.seed &+ 1000 &+ UInt64(i)), n: 8)
                + o.hold * (s - start).square().sum(axis: -1).mean()
        }
        let s = Self.unit(average)
        eval(s)
        return s
    }

    private func settle(
        _ items: [Item], from start: MLXArray, _ o: Options, progress: (Double) -> Void
    ) throws -> MLXArray {
        let teacher: Float = 3
        let steps = 8
        // The polished voice speaking each clip at the gentler guidance: every state and velocity.
        var bank = [(x: MLXArray, v: MLXArray)]()
        for (j, item) in items.enumerated() {
            try Task.checkCancellation()
            var x = MLXRandom.normal([1, 144, item.latent.dim(2)], key: MLXRandom.key(o.seed &+ 50 &+ UInt64(j)))
            var xs = [MLXArray](), vs = [MLXArray]()
            for k in 0 ..< steps {
                let v = velocity(start, x, item, t: MLXArray([Float(k) / Float(steps)]), guidance: teacher)
                xs.append(x)
                vs.append(v)
                x = x + v / Float(steps)
                eval(x, v)
            }
            bank.append((concatenated(xs, axis: 0), concatenated(vs, axis: 0)))
        }
        var random = SplitMix(state: o.seed)
        let picks = (0 ..< o.settleSteps).map { _ -> [Int32] in
            let a = Int(random.next() % UInt64(steps))
            let b = (a + 1 + Int(random.next() % UInt64(steps - 1))) % steps
            return [Int32(a), Int32(b)]
        }
        let p = try descend(start, steps: o.settleSteps, rate: 2e-3, floor: 1e-4, progress: progress) { i, q in
            let j = i % items.count
            let ix = MLXArray(picks[i])
            let v = self.velocity(
                Self.unit(q), take(bank[j].x, ix, axis: 0), items[j],
                t: ix.asType(.float32) / Float(steps), guidance: self.model.cfgScale)
            return abs(v - take(bank[j].v, ix, axis: 0)).mean()
        }
        let s = Self.unit(p)
        eval(s)
        return s
    }
}

private struct SplitMix {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
