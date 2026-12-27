struct Uniforms {
  resolution : vec2f,
  time       : f32,
  debrisCount: f32,
  camPos     : vec3f,
  zNear      : f32,
  camRight   : vec3f,
  zFar       : f32,
  camUp      : vec3f,
  fovTan     : f32,
  camFwd     : vec3f,
  pad4       : f32,
  worldSize  : vec3f,
  pad5       : f32,
  blast      : vec4f,
};

struct Debris {
  posSize : vec4f, // xyz = 中心座標, w = 半徑 (half-extent)
  rotQuat : vec4f, // xyzw = 單位四元數 (0,0,0,1 為無旋轉)
  info    : vec4f, // x = 材質ID, y = 1.0表示啟用
};

@group(0) @binding(0) var<uniform> u : Uniforms;
@group(0) @binding(1) var<storage, read> debris : array<Debris>;

// 6 個面 × 4 頂點 (CCW 朝外，對應右手座標系)
var<private> CUBE_POS : array<vec3f, 24> = array<vec3f, 24>(
  // +X
  vec3f( 1.0, -1.0,  1.0), vec3f( 1.0, -1.0, -1.0), vec3f( 1.0,  1.0, -1.0), vec3f( 1.0,  1.0,  1.0),
  // -X
  vec3f(-1.0, -1.0, -1.0), vec3f(-1.0, -1.0,  1.0), vec3f(-1.0,  1.0,  1.0), vec3f(-1.0,  1.0, -1.0),
  // +Y
  vec3f(-1.0,  1.0,  1.0), vec3f( 1.0,  1.0,  1.0), vec3f( 1.0,  1.0, -1.0), vec3f(-1.0,  1.0, -1.0),
  // -Y
  vec3f(-1.0, -1.0, -1.0), vec3f( 1.0, -1.0, -1.0), vec3f( 1.0, -1.0,  1.0), vec3f(-1.0, -1.0,  1.0),
  // +Z
  vec3f(-1.0, -1.0,  1.0), vec3f( 1.0, -1.0,  1.0), vec3f( 1.0,  1.0,  1.0), vec3f(-1.0,  1.0,  1.0),
  // -Z
  vec3f( 1.0, -1.0, -1.0), vec3f(-1.0, -1.0, -1.0), vec3f(-1.0,  1.0, -1.0), vec3f( 1.0,  1.0, -1.0)
);

var<private> CUBE_NORMALS : array<vec3f, 6> = array<vec3f, 6>(
  vec3f( 1.0,  0.0,  0.0),
  vec3f(-1.0,  0.0,  0.0),
  vec3f( 0.0,  1.0,  0.0),
  vec3f( 0.0, -1.0,  0.0),
  vec3f( 0.0,  0.0,  1.0),
  vec3f( 0.0,  0.0, -1.0)
);

var<private> CUBE_INDICES : array<u32, 36> = array<u32, 36>(
   0u,  1u,  2u,   0u,  2u,  3u,
   4u,  5u,  6u,   4u,  6u,  7u,
   8u,  9u, 10u,   8u, 10u, 11u,
  12u, 13u, 14u,  12u, 14u, 15u,
  16u, 17u, 18u,  16u, 18u, 19u,
  20u, 21u, 22u,  20u, 22u, 23u
);

var<private> CUBE_UVS : array<vec2f, 6> = array<vec2f, 6>(
  vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0),
  vec2f(0.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0)
);

struct VSOut {
  @builtin(position) pos         : vec4f,
  @location(0) worldPos          : vec3f,
  @location(1) worldNormal       : vec3f,
  @location(2) faceUv            : vec2f,
  @location(3) @interpolate(flat) matId : u32,
};

fn quatNormalize(q : vec4f) -> vec4f {
  let lenSq = dot(q, q);
  if (lenSq < 1e-8) {
    return vec4f(0.0, 0.0, 0.0, 1.0);
  }
  return q * inverseSqrt(lenSq);
}

fn quatRotate(q : vec4f, v : vec3f) -> vec3f {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn getVoxelColor(id : u32) -> vec3f {
  switch (id) {
    case 1u: { return vec3f(0.24, 0.68, 0.28); } // 草地
    case 2u: { return vec3f(0.46, 0.30, 0.18); } // 泥土
    case 3u: { return vec3f(0.42, 0.44, 0.48); } // 岩石
    case 4u: { return vec3f(0.10, 0.46, 0.82); } // 水
    case 5u: { return vec3f(0.35, 0.22, 0.12); } // 樹幹
    case 6u: { return vec3f(0.18, 0.55, 0.22); } // 樹葉
    default: { return vec3f(1.0, 0.0, 1.0); }
  }
}

fn getFogSky(rd : vec3f, sunDir : vec3f) -> vec3f {
  let skyT = clamp(rd.y * 0.5 + 0.5, 0.0, 1.0);
  let horizonCol = vec3f(0.08, 0.13, 0.24);
  let zenithCol  = vec3f(0.015, 0.025, 0.065);
  var col = mix(horizonCol, zenithCol, pow(skyT, 0.75));
  let bandCoord = rd.y * 0.75 + rd.x * 0.45 - rd.z * 0.35;
  let band = exp(-bandCoord * bandCoord * 14.0);
  let nebulaWave = sin(rd.x * 5.0 + rd.z * 3.0) * 0.5 + 0.5;
  col += mix(vec3f(0.08, 0.18, 0.36), vec3f(0.22, 0.10, 0.32), nebulaWave) * band * 0.38;
  let sunDot = max(dot(rd, sunDir), 0.0);
  col += vec3f(1.0, 0.82, 0.55) * pow(sunDot, 12.0) * 0.22;
  return col;
}

@vertex
fn vs_main(
  @builtin(vertex_index) vid : u32,
  @builtin(instance_index) iid : u32
) -> VSOut {
  var out : VSOut;
  if (iid >= arrayLength(&debris)) {
    out.pos = vec4f(2.0, 2.0, 2.0, 1.0);
    return out;
  }

  let d = debris[iid];
  let r = d.posSize.w;
  if (d.info.y < 0.5 || r <= 0.001) {
    out.pos = vec4f(2.0, 2.0, 2.0, 1.0);
    return out;
  }

  let faceIdx = vid / 6u;
  let cornerIdx = CUBE_INDICES[vid];
  let q = quatNormalize(d.rotQuat);

  let localPos = CUBE_POS[cornerIdx] * r;
  let worldPos = d.posSize.xyz + quatRotate(q, localPos);
  let worldNormal = quatRotate(q, CUBE_NORMALS[faceIdx]);

  // 與 ray_dda.wgsl 射線完全一致的相機座標與透視投影
  let rel = worldPos - u.camPos;
  let xc = dot(rel, u.camRight);
  let yc = dot(rel, u.camUp);
  let zc = dot(rel, u.camFwd);

  let aspect = u.resolution.x / max(u.resolution.y, 1.0);
  let k = u.zFar / (u.zFar - u.zNear);

  out.pos = vec4f(
    xc / (u.fovTan * aspect),
    yc / u.fovTan,
    k * (zc - u.zNear),
    zc
  );
  out.worldPos = worldPos;
  out.worldNormal = worldNormal;
  out.faceUv = CUBE_UVS[vid % 6u];
  out.matId = u32(d.info.x);
  return out;
}

@fragment
fn fs_main(in : VSOut) -> @location(0) vec4f {
  let sunAngle = u.time * 0.15 + 0.6;
  let sunDir = normalize(vec3f(cos(sunAngle) * 0.72, 0.68, sin(sunAngle) * 0.72));

  let viewVec = in.worldPos - u.camPos;
  let dist = length(viewVec);
  let rd = viewVec / max(dist, 0.001);

  let albedo = getVoxelColor(in.matId);
  let n = normalize(in.worldNormal);

  let ndl = max(dot(n, sunDir), 0.0);
  let hemi = n.y * 0.25 + 0.75;

  var spec = 0.0;
  if (in.matId == 4u) {
    let halfV = normalize(sunDir - rd);
    spec = pow(max(dot(n, halfV), 0.0), 48.0) * 1.1;
  }

  // 跟隨旋轉方塊移動的局部邊緣 AO
  let edge = min(min(in.faceUv.x, 1.0 - in.faceUv.x), min(in.faceUv.y, 1.0 - in.faceUv.y));
  let edgeAO = smoothstep(0.0, 0.06, edge) * 0.15 + 0.85;

  var litColor = albedo * (ndl * 0.92 + hemi * 0.30) * edgeAO + vec3f(spec);

  if (u.blast.w > 0.01) {
    let toBlast = u.blast.xyz - in.worldPos;
    let bDistSq = dot(toBlast, toBlast);
    let bDist = sqrt(bDistSq);
    let bDir = toBlast / max(bDist, 0.001);
    let bNdl = max(dot(n, bDir), 0.0);
    let atten = u.blast.w / (1.0 + bDistSq * 0.018);
    litColor += albedo * vec3f(1.0, 0.58, 0.18) * (bNdl * 0.8 + 0.2) * atten * 4.5;
  }

  let skyColor = getFogSky(rd, sunDir);
  let fogFactor = clamp((dist - 220.0) / 320.0, 0.0, 0.45);
  var color = mix(litColor, skyColor, fogFactor * fogFactor);

  color = color / (color + vec3f(1.0));
  color = pow(color, vec3f(1.0 / 2.2));
  return vec4f(color, 1.0);
}