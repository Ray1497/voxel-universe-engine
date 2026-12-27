struct Uniforms {
  resolution : vec2f,
  time       : f32,
  pad0       : f32,
  camPos     : vec3f,
  pad1       : f32,
  camRight   : vec3f,
  pad2       : f32,
  camUp      : vec3f,
  pad3       : f32,
  camFwd     : vec3f,
  gridSize   : f32,
};

@group(0) @binding(0) var<uniform> u : Uniforms;
@group(0) @binding(1) var<storage, read> voxels : array<u32>;

struct VSOut {
  @builtin(position) pos : vec4f,
};

// 全螢幕三角形技巧：不綁頂點緩衝區，直接生出蓋滿螢幕的三角形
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

// 讀取體素 (0=空氣, 1=草地, 2=泥土, 3=岩石, 4=水, 5=樹幹, 6=樹葉)
fn getVoxel(p : vec3i, s : i32) -> u32 {
  if (p.x < 0 || p.y < 0 || p.z < 0 || p.x >= s || p.y >= s || p.z >= s) {
    return 0u;
  }
  return voxels[p.x + p.y * s + p.z * s * s];
}

fn getVoxelColor(id : u32) -> vec3f {
  switch (id) {
    case 1u: { return vec3f(0.24, 0.68, 0.28); }
    case 2u: { return vec3f(0.46, 0.30, 0.18); }
    case 3u: { return vec3f(0.42, 0.44, 0.48); }
    case 4u: { return vec3f(0.12, 0.48, 0.85); }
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

  let s = i32(u.gridSize);
  let box = intersectBox(ro, rd, vec3f(0.0), vec3f(u.gridSize));
  if (box.y < max(box.x, 0.0)) {
    return hit;
  }

  let tStart = max(box.x, 0.0) + 0.0001;
  let startPos = ro + rd * tStart;

  var mapPos = vec3i(floor(clamp(startPos, vec3f(0.0), vec3f(u.gridSize - 0.001))));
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
        mapPos.x >= s || mapPos.y >= s || mapPos.z >= s) {
      break;
    }

    let id = getVoxel(mapPos, s);
    if (id != 0u) {
      hit.found = true;
      hit.id = id;
      hit.dist = t;
      hit.pos = ro + rd * t;
      if (i == 0) {
        let center = vec3f(u.gridSize) * 0.5;
        let rel = (startPos - center) / center;
        let a = abs(rel);
        if (a.x > a.y && a.x > a.z) { hit.normal = vec3f(sign(rel.x), 0.0, 0.0); }
        else if (a.y > a.z)         { hit.normal = vec3f(0.0, sign(rel.y), 0.0); }
        else                        { hit.normal = vec3f(0.0, 0.0, sign(rel.z)); }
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

  // 太陽緩慢繞行，讓光影即時變化
  let sunAngle = u.time * 0.25 + 0.6;
  let sunDir = normalize(vec3f(cos(sunAngle) * 0.7, 0.8, sin(sunAngle) * 0.7));

  let skyT = clamp(rd.y * 0.5 + 0.5, 0.0, 1.0);
  var color = mix(vec3f(0.05, 0.07, 0.12), vec3f(0.18, 0.35, 0.62), skyT);
  color += vec3f(1.0, 0.9, 0.7) * pow(max(dot(rd, sunDir), 0.0), 64.0) * 0.6;

  let hit = traceVoxels(ro, rd, 128);
  if (hit.found) {
    let albedo = getVoxelColor(hit.id);
    let shadowHit = traceVoxels(hit.pos + hit.normal * 0.02, sunDir, 64);
    let shadow = select(1.0, 0.25, shadowHit.found);

    let ndl = max(dot(hit.normal, sunDir), 0.0);
    let hemi = hit.normal.y * 0.25 + 0.75;
    let diff = ndl * shadow;

    var spec = 0.0;
    if (hit.id == 4u) {
      let halfV = normalize(sunDir - rd);
      spec = pow(max(dot(hit.normal, halfV), 0.0), 32.0) * 0.8 * shadow;
    }

    let f = fract(hit.pos);
    let edge = min(min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)), min(f.z, 1.0 - f.z));
    let edgeAO = smoothstep(0.0, 0.06, edge) * 0.15 + 0.85;

    color = albedo * (diff * 0.9 + hemi * 0.32) * edgeAO + vec3f(spec);
  }

  // ACES 色調映射 + Gamma 校正
  color = color / (color + vec3f(1.0));
  color = pow(color, vec3f(1.0 / 2.2));
  return vec4f(color, 1.0);
}