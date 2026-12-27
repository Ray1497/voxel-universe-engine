struct Uniforms {
  resolution : vec2f,
  time       : f32,
  debrisCount: f32,
  camPos     : vec3f,
  pad1       : f32,
  camRight   : vec3f,
  pad2       : f32,
  camUp      : vec3f,
  pad3       : f32,
  camFwd     : vec3f,
  pad4       : f32,
  worldSize  : vec3f,
  pad5       : f32,
};

struct Debris {
  posSize : vec4f,
  info    : vec4f,
};

@group(0) @binding(0) var<uniform> u : Uniforms;
@group(0) @binding(1) var<storage, read> macroGrid : array<u32>;
@group(0) @binding(2) var<storage, read> chunkPool : array<u32>;
@group(0) @binding(3) var<storage, read> debris : array<Debris>;

struct VSOut {
  @builtin(position) pos : vec4f,
};

@vertex
fn vs_main(@builtin(vertex_index) vid : u32) -> VSOut {
  var pos = array<vec2f, 3>(
    vec2f(-1.0, -1.0),
    vec2f( 3.0, -1.0),
    vec2f(-1.0,  3.0)
  );
  var out : VSOut;
  out.pos = vec4f(pos[vid], 0.0, 1.0);
  return out;
}

@fragment
fn fs_main(@builtin(position) fragCoord : vec4f) -> @location(0) vec4f {
  // 強制使用所有 binding，避免 layout: 'auto' 把沒用到的 binding 移除
  let dummy = u.time * 0.0 + f32(macroGrid[0]) * 0.0 + f32(chunkPool[0]) * 0.0 + debris[0].info.y * 0.0;
  return vec4f(0.1, 0.5, 0.9, 1.0) + vec4f(dummy);
}