import Foundation
import Metal

let shaderPath = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "kernels/metal/quant/viterbi_u24_k2p5.metal"
let source = try String(contentsOfFile: shaderPath, encoding: .utf8)
guard let device = MTLCreateSystemDefaultDevice() else { fatalError("no Metal device") }
let lib = try device.makeLibrary(source: source, options: nil)
guard let fn = lib.makeFunction(name: "kir_metal_viterbi_u24_k2p5") else { fatalError("kernel missing") }
let pipe = try device.makeComputePipelineState(function: fn)

var src = [Float](repeating: 0, count: 256)
for i in 0..<256 { src[i] = Float(sin(Double(i) * 0.13) * 4.0 + cos(Double(i) * 0.031) * 2.0) }
var q = [Int8](repeating: 0, count: 256)
var words = [UInt32](repeating: 0, count: 20)

let sb = device.makeBuffer(bytes: src, length: 256 * 4, options: .storageModeShared)!
let qb = device.makeBuffer(bytes: q, length: 256, options: .storageModeShared)!
let wb = device.makeBuffer(bytes: words, length: 20 * 4, options: .storageModeShared)!
let queue = device.makeCommandQueue()!
let cmd = queue.makeCommandBuffer()!
let enc = cmd.makeComputeCommandEncoder()!
enc.setComputePipelineState(pipe)
enc.setBuffer(sb, offset: 0, index: 0)
enc.setBuffer(qb, offset: 0, index: 1)
enc.setBuffer(wb, offset: 0, index: 2)
enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
enc.endEncoding()
cmd.commit()
cmd.waitUntilCompleted()

q = Array(UnsafeBufferPointer(start: qb.contents().bindMemory(to: Int8.self, capacity: 256), count: 256))
words = Array(UnsafeBufferPointer(start: wb.contents().bindMemory(to: UInt32.self, capacity: 20), count: 20))
var err: Double = 0
for i in 0..<256 { let d = Double(src[i] - Float(q[i])); err += d * d }
print("metal ok q=\(Array(q.prefix(8))) words0=\(String(format: "%08x", words[0])) mse=\(err / 256.0)")
q.withUnsafeBytes { try! Data($0).write(to: URL(fileURLWithPath: "/tmp/metal_q.bin")) }
words.withUnsafeBytes { try! Data($0).write(to: URL(fileURLWithPath: "/tmp/metal_words.bin")) }
