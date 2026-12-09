// Uniforms shared by all kernels.
struct Call { n: u32, p0: u32, p1: u32, p2: u32 }
struct P {
    k4: u32,      // K / 4 (u32 words per input row)
    ncols: u32,   // output columns
    f: i32,       // output fraction bits
    mode: u32,    // gemm: 0 = write, 1 = residual add
    layer: u32,
    seqs: u32,
    cap: u32,
    window: u32,
    dy0: vec2<u32>,
    a8: u32,      // gemm: 1 = int8 activations (W8A8 test path)
    sinks: u32,   // attention sinks
}
struct Row { seq: u32, pos: u32, token: u32 }
@group(0) @binding(0) var<uniform> call: Call;
@group(0) @binding(1) var<uniform> p: P;
