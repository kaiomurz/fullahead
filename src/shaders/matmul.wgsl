// Tiled 16×16 matrix multiply: C = A × B
// Buffers: A (M×K), B (K×N) — read-only storage; C (M×N) — read-write storage.
// Uniform: Dims { M, N, K, pad }.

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

const TILE: u32 = 16u;

var<workgroup> tile_a: array<f32, 256>; // TILE × TILE
var<workgroup> tile_b: array<f32, 256>; // TILE × TILE

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = gid.y;  // global row index → maps to C row
    let col = gid.x;  // global col index → maps to C col

    let M = dims.M;
    let N = dims.N;
    let K = dims.K;

    var acc: f32 = 0.0;
    let num_tiles = (K + TILE - 1u) / TILE;

    for (var t: u32 = 0u; t < num_tiles; t++) {
        // Load A[row, t*TILE + lid.x] → tile_a[lid.y][lid.x]
        let a_col = t * TILE + lid.x;
        if row < M && a_col < K {
            tile_a[lid.y * TILE + lid.x] = a[row * K + a_col];
        } else {
            tile_a[lid.y * TILE + lid.x] = 0.0;
        }

        // Load B[t*TILE + lid.y, col] → tile_b[lid.y][lid.x]
        let b_row = t * TILE + lid.y;
        if b_row < K && col < N {
            tile_b[lid.y * TILE + lid.x] = b[b_row * N + col];
        } else {
            tile_b[lid.y * TILE + lid.x] = 0.0;
        }

        workgroupBarrier();

        for (var k: u32 = 0u; k < TILE; k++) {
            acc += tile_a[lid.y * TILE + k] * tile_b[k * TILE + lid.x];
        }

        workgroupBarrier();
    }

    if row < M && col < N {
        c[row * N + col] = acc;
    }
}
