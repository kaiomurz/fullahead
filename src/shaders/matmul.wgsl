// Register-blocked 64×64 matrix multiply: C = A × B
// Buffers: A (M×K), B (K×N) — read-only storage; C (M×N) — read-write storage.
// Uniform: Dims { M, N, K, pad }.
//
// Each workgroup computes a 64×64 output block with 256 threads. Every thread
// owns a 4×4 sub-grid, so each thread holds 16 accumulators and reuses each
// loaded A and B element across four multiply-adds.

struct Dims {
    M: u32,
    N: u32,
    K: u32,
    pad: u32,
}

@group(0) @binding(0) var<storage, read>       a    : array<f32>;
@group(0) @binding(1) var<storage, read>       b    : array<f32>;
@group(0) @binding(2) var<storage, read_write> c    : array<f32>;
@group(0) @binding(3) var<uniform>             dims : Dims;

const BM: u32 = 64u; // rows of the output block
const BN: u32 = 64u; // columns of the output block
const BK: u32 = 16u; // depth of one K step

var<workgroup> tile_a: array<f32, 1024>; // BM × BK
var<workgroup> tile_b: array<f32, 1024>; // BK × BN

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let M = dims.M;
    let N = dims.N;
    let K = dims.K;

    // Origin of this workgroup's output block and this thread's sub-grid.
    let block_row = wg.y * BM;
    let block_col = wg.x * BN;
    let tx = lid.x; // 0..15, selects the sub-grid columns
    let ty = lid.y; // 0..15, selects the sub-grid rows
    let tid = ty * 16u + tx; // 0..255, used for cooperative loads

    var acc: array<f32, 16>; // 4×4 sub-grid, indexed acc[r * 4 + c]
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        acc[i] = 0.0;
    }

    let num_k = (K + BK - 1u) / BK;
    for (var t: u32 = 0u; t < num_k; t = t + 1u) {
        let k0 = t * BK;

        // Load the 64×16 slice of A: 1024 elements, four per thread.
        for (var i: u32 = 0u; i < 4u; i = i + 1u) {
            let idx = tid + i * 256u;
            let row = idx / BK;
            let col = idx % BK;
            let gr = block_row + row;
            let gc = k0 + col;
            if gr < M && gc < K {
                tile_a[idx] = a[gr * K + gc];
            } else {
                tile_a[idx] = 0.0;
            }
        }

        // Load the 16×64 slice of B: 1024 elements, four per thread.
        for (var i: u32 = 0u; i < 4u; i = i + 1u) {
            let idx = tid + i * 256u;
            let row = idx / BN;
            let col = idx % BN;
            let gr = k0 + row;
            let gc = block_col + col;
            if gr < K && gc < N {
                tile_b[idx] = b[gr * N + gc];
            } else {
                tile_b[idx] = 0.0;
            }
        }

        workgroupBarrier();

        // 16 fused multiply-add steps per accumulator, with the A and B
        // fragments for this K step held in registers.
        for (var kk: u32 = 0u; kk < BK; kk = kk + 1u) {
            var av: array<f32, 4>;
            var bv: array<f32, 4>;
            for (var r: u32 = 0u; r < 4u; r = r + 1u) {
                av[r] = tile_a[(ty * 4u + r) * BK + kk];
            }
            for (var cc: u32 = 0u; cc < 4u; cc = cc + 1u) {
                bv[cc] = tile_b[kk * BN + tx * 4u + cc];
            }
            for (var r: u32 = 0u; r < 4u; r = r + 1u) {
                for (var cc: u32 = 0u; cc < 4u; cc = cc + 1u) {
                    acc[r * 4u + cc] = acc[r * 4u + cc] + av[r] * bv[cc];
                }
            }
        }

        workgroupBarrier();
    }

    // Write the 4×4 sub-grid back to C.
    for (var r: u32 = 0u; r < 4u; r = r + 1u) {
        let gr = block_row + ty * 4u + r;
        for (var cc: u32 = 0u; cc < 4u; cc = cc + 1u) {
            let gc = block_col + tx * 4u + cc;
            if gr < M && gc < N {
                c[gr * N + gc] = acc[r * 4u + cc];
            }
        }
    }
}
