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

const CHUNK_SIZE : i32 = 32;
const CHUNK_VOXELS : i32 = 32768;
const WORLD_CX : i32 = 8;
const WORLD_CY : i32 = 4;
const WORLD_CZ : i32 = 8;
const EMPTY_CHUNK : u32 = 0xffffffffu;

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

fn hash3(p : vec3f) -> f32 {
  let q = fract(p * vec3f(0.1031, 0.1030, 0.0973));
  let r = q + dot(q, q.yxz + 33.33);
  return fract((r.x + r.y) * r.z);
}

fn getVoxel(p : vec3i) -> u32 {
  if (p.x < 0 || p.y < 0 || p.z < 0 ||
      p.x >= 256 || p.y >= 128 || p.z >= 256) {
    return 0u;
  }
  let cx = p.x >> 5u;
  let cy = p.y >> 5u;
  let cz = p.z >> 5u;
  let slot = macroGrid[cx + cy * WORLD_CX + cz * WORLD_CX * WORLD_CY];
  if (slot == EMPTY_CHUNK) {
    return 0u;
  }
  let lx = p.x & 31;
  let ly = p.y & 31;
  let lz = p.z & 31;
  return chunkPool[i32(slot) * CHUNK_VOXELS + lx + ly * CHUNK_SIZE + lz * CHUNK_SIZE * CHUNK_SIZE];
}

fn getVoxelColor(id : u32) -> vec3f {
  switch (id) {
    case 1u: { return vec3f(0.24, 0.68, 0.28); }
    case 2u: { return vec3f(0.46, 0.30, 0.18); }
    case 3u: { return vec3f(0.42, 0.44, 0.48); }
    case 4u: { return vec3f(0.10, 0.46, 0.82); }
    case 5u: { return vec3f(0.35, 0.22, 0.12); }
    case 6u: { return vec3f(0.18, 0.55, 0.22); }
    default: { return vec3f(1.0, 0.0, 1.0); }
  }
}

fn intersectBox(ro : vec3f, rd : vec3f, bmin : vec3f, bmax : vec3f) -> vec2f {
  let invD = 1.0 / rd;
  let t0 = (bmin - ro) * invD;
  let t1 = (bmax - ro) * invD;
  let tmin = min(t0, t1);
  let tmax = max(t0, t1);
  return vec2f(max(max(tmin.x, tmin.y), tmin.z), min(min(tmax.x, tmax.y), tmax.z));
}

struct Hit {
  found  : bool,
  id     : u32,
  normal : vec3f,
  pos    : vec3f,
  dist   : f32,
};

fn traceVoxels(ro : vec3f, rd : vec3f, maxSteps : i32) -> Hit {
  var hit : Hit;
  hit.found = false;
  hit.dist = 1e9;

  let box = intersectBox(ro, rd, vec3f(0.0), u.worldSize);
  if (box.y < max(box.x, 0.0)) {
    return hit;
  }

  let tStart = max(box.x, 0.0) + 0.001;
  let startPos = clamp(ro + rd * tStart, vec3f(0.001), u.worldSize - vec3f(0.001));

  var mapPos = vec3i(floor(startPos));
  let stepDir = vec3i(sign(rd));
  let deltaDist = abs(1.0 / max(abs(rd), vec3f(1e-6)));

  var sideDist = vec3f(
    select((f32(mapPos.x) + 1.0 - startPos.x), (startPos.x - f32(mapPos.x)), rd.x < 0.0),
    select((f32(mapPos.y) + 1.0 - startPos.y), (startPos.y - f32(mapPos.y)), rd.y < 0.0),
    select((f32(mapPos.z) + 1.0 - startPos.z), (startPos.z - f32(mapPos.z)), rd.z < 0.0)
  ) * deltaDist;

  var mask = vec3f(0.0);
  var t = tStart;

  for (var i = 0; i < maxSteps; i++) {
    if (mapPos.x < 0 || mapPos.y < 0 || mapPos.z < 0 ||
        mapPos.x >= 256 || mapPos.y >= 128 || mapPos.z >= 256) {
      break;
    }

    let id = getVoxel(mapPos);
    if (id != 0u) {
      hit.found = true;
      hit.id = id;
      hit.dist = t;
      hit.pos = ro + rd * t;
      if (i == 0) {
        hit.normal = vec3f(0.0, 1.0, 0.0);
      } else {
        hit.normal = -vec3f(stepDir) * mask;
      }
      return hit;
    }

    if (sideDist.x < sideDist.y) {
      if (sideDist.x < sideDist.z) {
        t = tStart + sideDist.x;
        sideDist.x += deltaDist.x;
        mapPos.x += stepDir.x;
        mask = vec3f(1.0, 0.0, 0.0);
      } else {
        t = tStart + sideDist.z;
        sideDist.z += deltaDist.z;
        mapPos.z += stepDir.z;
        mask = vec3f(0.0, 0.0, 1.0);
      }
    } else {
      if (sideDist.y < sideDist.z) {
        t = tStart + sideDist.y;
        sideDist.y += deltaDist.y;
        mapPos.y += stepDir.y;
        mask = vec3f(0.0, 1.0, 0.0);
      } else {
        t = tStart + sideDist.z;
        sideDist.z += deltaDist.z;
        mapPos.z += stepDir.z;
        mask = vec3f(0.0, 0.0, 1.0);
      }
    }
  }
  return hit;
}

@fragment
fn fs_main(@builtin(position) fragCoord : vec4f) -> @location(0) vec4f {
  let uv = (fragCoord.xy / u.resolution) * 2.0 - 1.0;
  let aspect = u.resolution.x / u.resolution.y;
  let sx = uv.x * aspect;
  let sy = -uv.y;

  let rd = normalize(u.camFwd + sx * u.camRight * 0.65 + sy * u.camUp * 0.65);
  let ro = u.camPos;

  let sunAngle = u.time * 0.2 + 0.6;
  let sunDir = normalize(vec3f(cos(sunAngle) * 0.7, 0.8, sin(sunAngle) * 0.7));

  let skyT = clamp(rd.y * 0.5 + 0.5, 0.0, 1.0);
  var color = mix(vec3f(0.04, 0.06, 0.12), vec3f(0.16, 0.32, 0.58), skyT);

  // 確保 binding(3) debris 不被 layout: 'auto' 最佳化吃掉
  if (u.debrisCount > 0.0) {
    let dummy = debris[0].info.y;
    color += vec3f(dummy * 0.0);
  }

  let hit = traceVoxels(ro, rd, 220);

  if (hit.found) {
    var albedo = getVoxelColor(hit.id);
    var n = hit.normal;

    if (hit.id != 4u) {
      let cell = floor(hit.pos - n * 0.01);
      let jitter = (hash3(cell) - 0.5) * 0.14;
      albedo = clamp(albedo * (1.0 + jitter), vec3f(0.0), vec3f(1.0));
    }

    let ndl = max(dot(n, sunDir), 0.0);
    let hemi = n.y * 0.25 + 0.75;
    let diff = ndl * 0.85;

    let f = fract(hit.pos);
    let edge = min(min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)), min(f.z, 1.0 - f.z));
    let edgeAO = smoothstep(0.0, 0.06, edge) * 0.15 + 0.85;

    color = albedo * (diff + hemi * 0.32) * edgeAO;
  }

  color = color / (color + vec3f(1.0));
  color = pow(color, vec3f(1.0 / 2.2));
  return vec4f(color, 1.0);
}