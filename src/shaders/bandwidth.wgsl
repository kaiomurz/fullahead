// Device-side copy: dst = src, one vec4<f32> per thread per iteration.
// Both bindings are runtime-sized storage arrays; the element count comes from
// arrayLength and the grid size from num_workgroups, so no uniform is needed.
// The grid-stride loop keeps the dispatch inside the per-dimension workgroup
// limit for buffers larger than 256 × 65535 vec4.

@group(0) @binding(0) var<storage, read>       src : array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst : array<vec4<f32>>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let count = arrayLength(&dst);
    let stride = nwg.x * 256u;

    var index = gid.x;
    while index < count {
        dst[index] = src[index];
        index = index + stride;
    }
}
