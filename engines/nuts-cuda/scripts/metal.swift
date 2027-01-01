// Persistent Metal leapfrog worker. The caller owns adaptation and Metropolis decisions.
import Foundation
import Metal

enum Failure: Error { case noDevice, input, buffer, command }
let input = FileHandle.standardInput
let output = FileHandle.standardOutput
func readBlock(_ count: Int) throws -> Data {
    var data = Data()
    while data.count < count {
        guard let next = try input.read(upToCount: count - data.count) else { break }
        data.append(next)
    }
    if !data.isEmpty && data.count != count { throw Failure.input }
    return data
}

guard CommandLine.arguments.count == 3,
      let dim = Int(CommandLine.arguments[1]), let chains = Int(CommandLine.arguments[2]),
      dim >= 8, dim <= 512, chains > 0 else { throw Failure.input }
guard let gpu = MTLCreateSystemDefaultDevice(), let queue = gpu.makeCommandQueue() else {
    throw Failure.noDevice
}
let source = """
#include <metal_stdlib>
using namespace metal;
constant int D = \(dim);
constant int G = (D-6)/2;

// Layout: population intercept and slope, log scales, Fisher correlation,
// pairs of standard normal offsets, log residual scale.
inline void gradient(device const float *m, thread const float *q, thread float *d) {
    float t0=exp(q[2]), t1=exp(q[3]), rho=tanh(q[4]), l=1.0f/cosh(q[4]);
    float sigma=exp(q[D-1]), inv=1.0f/(sigma*sigma);
    d[0]=-q[0]*m[0];
    d[1]=-q[1]*m[0];
    d[2]=1.0f-t0*t0*m[1];
    d[3]=1.0f-t1*t1*m[1];
    d[4]=-2.0f*m[2]*rho;
    d[D-1]=1.0f-sigma*sigma*m[1];
    for (int i=0; i<G; ++i) {
        device const float *v=m+3+6*i;
        int j=5+2*i;
        float z=q[j], w=q[j+1], ua=t0*z, ub=t1*(rho*z+l*w);
        float b=q[1]+ub;
        float r=(v[2]-q[0]-ua)-b*v[1], delta=v[4]-b;
        float da=v[0]*r*inv, db=v[3]*delta*inv+v[1]*da;
        d[0]+=da;
        d[1]+=db;
        d[2]+=ua*da;
        d[3]+=ub*db;
        d[4]+=t1*(l*l*z-rho*l*w)*db;
        d[j]=t0*da+t1*rho*db-z;
        d[j+1]=t1*l*db-w;
        d[D-1]+=(v[5]+v[3]*delta*delta+v[0]*r*r)*inv-v[0];
    }
}

kernel void integrate(device const float *model [[buffer(0)]],
                      device float *state [[buffer(1)]],
                      uint chain [[thread_position_in_grid]]) {
    device float *row = state+chain*(3*D+1);
    int steps=int(row[0]);
    float q[D], p[D], d[D];
    for (int j=0; j<D; ++j) { q[j]=row[1+j]; p[j]=row[1+D+j]; }
    gradient(model,q,d);
    for (int k=0; k<steps; ++k) {
        for (int j=0; j<D; ++j) {
            float h=row[1+2*D+j];
            p[j]+=0.5f*h*d[j];
            q[j]+=h*p[j];
        }
        gradient(model,q,d);
        for (int j=0; j<D; ++j) p[j]+=0.5f*row[1+2*D+j]*d[j];
    }
    for (int j=0; j<D; ++j) {
        row[1+j]=q[j]; row[1+D+j]=p[j]; row[1+2*D+j]=d[j];
    }
}
"""
let options = MTLCompileOptions()
options.mathMode = .safe
let library = try gpu.makeLibrary(source: source, options: options)
guard let kernel = library.makeFunction(name: "integrate") else { throw Failure.command }
let pipeline = try gpu.makeComputePipelineState(function: kernel)
let modelBytes = 4*(3+6*((dim-6)/2))
let batchBytes = 4*chains*(3*dim+1)
guard let model = gpu.makeBuffer(length: modelBytes, options: .storageModeShared),
      let state = gpu.makeBuffer(length: batchBytes, options: .storageModeShared) else {
    throw Failure.buffer
}
let stats = try readBlock(modelBytes)
guard stats.count == modelBytes else { throw Failure.input }
stats.copyBytes(to: model.contents().assumingMemoryBound(to: UInt8.self), count: modelBytes)
while true {
    let data = try readBlock(batchBytes)
    if data.isEmpty { break }
    try autoreleasepool {
        data.copyBytes(to: state.contents().assumingMemoryBound(to: UInt8.self), count: batchBytes)
        guard let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder()
            else { throw Failure.command }
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(model, offset: 0, index: 0)
        encoder.setBuffer(state, offset: 0, index: 1)
        encoder.dispatchThreads(MTLSize(width: chains, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(chains, pipeline.threadExecutionWidth), height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else { throw Failure.command }
        try output.write(contentsOf: Data(bytes: state.contents(), count: batchBytes))
    }
}
