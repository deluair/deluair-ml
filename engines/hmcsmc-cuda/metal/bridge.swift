// C interface for the NumPy adaptation driver. Buffer contents are shared with
// the GPU until the command finishes. All calls from the driver are synchronous.
import Foundation
import Metal

private final class Engine {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let pipeline: MTLComputePipelineState
    var buffers = [Int: MTLBuffer]()

    init?(_ source: String) throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else { return nil }
        let options = MTLCompileOptions()
        options.mathMode = .safe
        let library = try device.makeLibrary(source: source, options: options)
        guard let function = library.makeFunction(name: "transition") else { return nil }
        self.device = device
        self.queue = queue
        self.pipeline = try device.makeComputePipelineState(function: function)
    }

    func run(_ count: Int, _ input: UnsafeRawPointer, _ op: UnsafeRawPointer,
             _ settings: UnsafeRawPointer, _ output: UnsafeMutableRawPointer) -> Int32 {
        guard let cmd = queue.makeCommandBuffer(),
              let encoder = cmd.makeComputeCommandEncoder() else { return 1 }
        encoder.setComputePipelineState(pipeline)
        let sizes = [count * 96 * 4, 8 * 9 * 4, 5 * 4, count * 28 * 4]
        let src = [input, op, settings]
        for (i, size) in sizes.enumerated() {
            if (buffers[i]?.length ?? 0) < size {
                buffers[i] = device.makeBuffer(length: size, options: .storageModeShared)
            }
            guard let buf = buffers[i] else { encoder.endEncoding(); return 2 }
            if i < src.count { memcpy(buf.contents(), src[i], size) }
            encoder.setBuffer(buf, offset: 0, index: i)
        }
        encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: pipeline.threadExecutionWidth, height: 1, depth: 1))
        encoder.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed, let result = buffers[3] else { return 3 }
        memcpy(output, result.contents(), sizes[3])
        return 0
    }
}

@_cdecl("create_engine")
public func createEngine(_ source: UnsafePointer<CChar>) -> UnsafeMutableRawPointer? {
    do {
        guard let engine = try Engine(String(cString: source)) else { return nil }
        return Unmanaged.passRetained(engine).toOpaque()
    } catch { NSLog("%@", String(describing: error)); return nil }
}

@_cdecl("release_engine")
public func releaseEngine(_ ptr: UnsafeMutableRawPointer) {
    Unmanaged<Engine>.fromOpaque(ptr).release()
}

@_cdecl("advance")
public func advance(_ ptr: UnsafeMutableRawPointer, _ n: Int32,
                    _ input: UnsafeRawPointer, _ op: UnsafeRawPointer,
                    _ settings: UnsafeRawPointer, _ output: UnsafeMutableRawPointer) -> Int32 {
    if n < 1 || n > 1000000 { return 4 }
    return autoreleasepool {
        Unmanaged<Engine>.fromOpaque(ptr).takeUnretainedValue()
            .run(Int(n), input, op, settings, output)
    }
}
