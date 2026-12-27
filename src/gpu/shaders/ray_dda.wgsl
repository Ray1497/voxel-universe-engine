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
  worldSize  : vec3f, // 256.0, 128.0, 256.0
  pad5       : f32,
  blast      : vec4f, // xyz = 爆炸位置, w = 火光強度
  debrisMin  : vec4f, // xyz = 所有碎塊外包圍盒最小角
  debrisMax  : vec4f, // xyz = 所有碎塊外包圍盒最大角
};

struct Debris {
  posSize : vec4f, // xyz = 中心座標, w = 半徑(大小)
  info    : vec4f, // x = 體素材質ID, y = 1.0表示啟用
};

@group(0) @binding(0) var<uniform> u : Uniforms;
@group(0) @binding(1) var<storage, read> macroGrid : array<u32>;
@group(0) @binding(2) var<storage, read> chunkPool : array<u32>;
@group(0) @binding(3) var<storage, read> debris : array<Debris>;

const CHUNK_SIZE : i32 = 32;
const CHUNK_VOXELS : i32 = 32768; // 32 * 32 * 32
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

// 程序化星際背景：深空漸層 + 星雲色帶 + 閃爍星辰 + 太陽散射光暈
fn getSpaceSky(rd : vec3f, sunDir : vec3f) -> vec3f {
  let skyT = clamp(rd.y * 0.5 + 0.5, 0.0, 1.0);
  let horizonCol = vec3f(0.08, 0.13, 0.24);
  let zenithCol  = vec3f(0.015, 0.025, 0.065);
  var col = mix(horizonCol, zenithCol, pow(skyT, 0.75));

  // 微微傾斜的銀河星雲色帶
  let bandCoord = rd.y * 0.75 + rd.x * 0.45 - rd.z * 0.35;
  let band = exp(-bandCoord * bandCoord * 14.0);
  let nebulaWave = sin(rd.x * 5.0 + rd.z * 3.0) * 0.5 + 0.5;
  let nebulaCol = mix(vec3f(0.08, 0.18, 0.36), vec3f(0.22, 0.10, 0.32), nebulaWave);
  col += nebulaCol * band * 0.38;

  // 遠方閃爍星空（雙層網格，避免規律感）
  let starGrid1 = floor(rd * 180.0);
  let s1 = hash3(starGrid1);
  if (s1 > 0.9965) {
    let twinkle = 0.65 + 0.35 * sin(u.time * 2.5 + s1 * 120.0);
    let starTint = mix(vec3f(0.8, 0.9, 1.0), vec3f(1.0, 0.9, 0.75), fract(s1 * 73.1));
    col += starTint * twinkle * (s1 - 0.9965) * 320.0;
  }

  let starGrid2 = floor(rd * 95.0 + vec3f(17.3));
  let s2 = hash3(starGrid2);
  if (s2 > 0.9978) {
    col += vec3f(0.95, 0.97, 1.0) * 0.55;
  }

  // 太陽本體與大氣散射光暈
  let sunDot = max(dot(rd, sunDir), 0.0);
  col += vec3f(1.0, 0.82, 0.55) * pow(sunDot, 12.0) * 0.22;
  col += vec3f(1.0, 0.92, 0.75) * pow(sunDot, 128.0) * 0.9;

  return col;
}

fn getMacroSlot(c : vec3i) -> u32 {
  if (c.x < 0 || c.y < 0 || c.z < 0 || c.x >= WORLD_CX || c.y >= WORLD_CY || c.z >= WORLD_CZ) {
    return EMPTY_CHUNK;
  }
  return macroGrid[c.x + c.y * WORLD_CX + c.z * WORLD_CX * WORLD_CY];
}

fn getVoxelInSlot(slot : u32, p : vec3i) -> u32 {
  let lx = p.x & 31;
  let ly = p.y & 31;
  let lz = p.z & 31;
  let pIdx = i32(slot) * CHUNK_VOXELS + lx + ly * CHUNK_SIZE + lz * CHUNK_SIZE * CHUNK_SIZE;
  return chunkPool[pIdx];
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

fn intersectBox(ro : vec3f, rd : vec3f, bmin : vec3f, bmax : vec3f) -> vec2f {
  let invD = 1.0 / rd;
  let t0 = (bmin - ro) * invD;
  let t1 = (bmax - ro) * invD;
  let tmin = min(t0, t1);
  let tmax = max(t0, t1);
  return vec2f(max(max(tmin.x, tmin.y), tmin.z), min(min(tmax.x, tmax.y), tmax.z));
}

fn intersectBoxFast(ro : vec3f, invD : vec3f, bmin : vec3f, bmax : vec3f) -> vec2f {
  let t0 = (bmin - ro) * invD;
  let t1 = (bmax - ro) * invD;
  let tmin = min(t0, t1);
  let tmax = max(t0, t1);
  return vec2f(max(max(tmin.x, tmin.y), tmin.z), min(min(tmax.x, tmax.y), tmax.z));
}

struct Hit {
  found    : bool,
  id       : u32,
  normal   : vec3f,
  pos      : vec3f,
  dist     : f32,
  isDebris : bool,
  edgeDist : f32,
};

fn traceChunkDDA(
  slot : u32,
  ro : vec3f,
  rd : vec3f,
  tEntry : f32,
  bmin : vec3f,
  bmax : vec3f,
  stepDir : vec3i,
  deltaDist : vec3f,
  entryNormal : vec3f
) -> Hit {
  var hit : Hit;
  hit.found = false;

  let startPos = clamp(ro + rd * (tEntry + 0.001), bmin + vec3f(0.0001), bmax - vec3f(0.0001));
  var mapPos = vec3i(floor(startPos));

  var sideDist = vec3f(
    select((f32(mapPos.x) + 1.0 - startPos.x), (startPos.x - f32(mapPos.x)), rd.x < 0.0),
    select((f32(mapPos.y) + 1.0 - startPos.y), (startPos.y - f32(mapPos.y)), rd.y < 0.0),
    select((f32(mapPos.z) + 1.0 - startPos.z), (startPos.z - f32(mapPos.z)), rd.z < 0.0)
  ) * deltaDist;

  let cMin = vec3i(floor(bmin));
  let cMax = cMin + vec3i(CHUNK_SIZE);
  var mask = vec3f(0.0);
  var t = tEntry;

  for (var i = 0; i < 96; i++) {
    if (mapPos.x < cMin.x || mapPos.y < cMin.y || mapPos.z < cMin.z ||
        mapPos.x >= cMax.x || mapPos.y >= cMax.y || mapPos.z >= cMax.z) {
      break;
    }

    let id = getVoxelInSlot(slot, mapPos);
    if (id != 0u) {
      hit.found = true;
      hit.id = id;
      hit.dist = t;
      hit.pos = ro + rd * t;
      if (i == 0) {
        hit.normal = entryNormal;
      } else {
        hit.normal = -vec3f(stepDir) * mask;
      }
      return hit;
    }

    if (sideDist.x < sideDist.y) {
      if (sideDist.x < sideDist.z) {
        t = tEntry + sideDist.x;
        sideDist.x += deltaDist.x;
        mapPos.x += stepDir.x;
        mask = vec3f(1.0, 0.0, 0.0);
      } else {
        t = tEntry + sideDist.z;
        sideDist.z += deltaDist.z;
        mapPos.z += stepDir.z;
        mask = vec3f(0.0, 0.0, 1.0);
      }
    } else {
      if (sideDist.y < sideDist.z) {
        t = tEntry + sideDist.y;
        sideDist.y += deltaDist.y;
        mapPos.y += stepDir.y;
        mask = vec3f(0.0, 1.0, 0.0);
      } else {
        t = tEntry + sideDist.z;
        sideDist.z += deltaDist.z;
        mapPos.z += stepDir.z;
        mask = vec3f(0.0, 0.0, 1.0);
      }
    }
  }
  return hit;
}

fn traceVoxels(ro : vec3f, rd : vec3f, maxMacroSteps : i32) -> Hit {
  var hit : Hit;
  hit.found = false;
  hit.dist = 1e9;

  let box = intersectBox(ro, rd, vec3f(0.0), u.worldSize);
  if (box.y < max(box.x, 0.0)) {
    return hit;
  }

  let tStart = max(box.x, 0.0) + 0.001;
  let startPos = clamp(ro + rd * tStart, vec3f(0.001), u.worldSize - vec3f(0.001));
  let cs = f32(CHUNK_SIZE);

  var cPos = vec3i(floor(startPos / cs));
  let stepDir = vec3i(sign(rd));
  let deltaDist = abs(1.0 / max(abs(rd), vec3f(1e-6)));
  let macroDelta = deltaDist * cs;

  let cellStart = startPos / cs;
  var sideDist = vec3f(
    select((f32(cPos.x) + 1.0 - cellStart.x), (cellStart.x - f32(cPos.x)), rd.x < 0.0),
    select((f32(cPos.y) + 1.0 - cellStart.y), (cellStart.y - f32(cPos.y)), rd.y < 0.0),
    select((f32(cPos.z) + 1.0 - cellStart.z), (cellStart.z - f32(cPos.z)), rd.z < 0.0)
  ) * macroDelta;

  var mask = vec3f(0.0);
  var t = tStart;

  for (var i = 0; i < maxMacroSteps; i++) {
    if (cPos.x < 0 || cPos.y < 0 || cPos.z < 0 ||
        cPos.x >= WORLD_CX || cPos.y >= WORLD_CY || cPos.z >= WORLD_CZ) {
      break;
    }

    let slot = getMacroSlot(cPos);
    if (slot != EMPTY_CHUNK) {
      let bmin = vec3f(cPos) * cs;
      let bmax = bmin + vec3f(cs);
      var entryNormal = -vec3f(stepDir) * mask;
      if (i == 0) {
        let center = u.worldSize * 0.5;
        let rel = (startPos - center) / center;
        let a = abs(rel);
        if (a.x > a.y && a.x > a.z) { entryNormal = vec3f(sign(rel.x), 0.0, 0.0); }
        else if (a.y > a.z)         { entryNormal = vec3f(0.0, sign(rel.y), 0.0); }
        else                        { entryNormal = vec3f(0.0, 0.0, sign(rel.z)); }
      }

      let cHit = traceChunkDDA(slot, ro, rd, t, bmin, bmax, stepDir, deltaDist, entryNormal);
      if (cHit.found) {
        return cHit;
      }
    }

    if (sideDist.x < sideDist.y) {
      if (sideDist.x < sideDist.z) {
        t = tStart + sideDist.x;
        sideDist.x += macroDelta.x;
        cPos.x += stepDir.x;
        mask = vec3f(1.0, 0.0, 0.0);
      } else {
        t = tStart + sideDist.z;
        sideDist.z += macroDelta.z;
        cPos.z += stepDir.z;
        mask = vec3f(0.0, 0.0, 1.0);
      }
    } else {
      if (sideDist.y < sideDist.z) {
        t = tStart + sideDist.y;
        sideDist.y += macroDelta.y;
        cPos.y += stepDir.y;
        mask = vec3f(0.0, 1.0, 0.0);
      } else {
        t = tStart + sideDist.z;
        sideDist.z += macroDelta.z;
        cPos.z += stepDir.z;
        mask = vec3f(0.0, 0.0, 1.0);
      }
    }
  }
  return hit;
}

fn traceDebris(ro : vec3f, rd : vec3f, currentBestDist : f32) -> Hit {
  var best : Hit;
  best.found = false;
  best.dist = currentBestDist;
  best.isDebris = false;
  best.edgeDist = 0.5;

  let count = min(i32(u.debrisCount), i32(arrayLength(&debris)));
  if (count <= 0 || u.debrisMax.x < u.debrisMin.x) {
    return best;
  }

  // 將除法提到迴圈外，避免每個碎塊重複算 1.0 / rd
  let safeSign = select(vec3f(1.0), vec3f(-1.0), rd < vec3f(0.0));
  let safeRd = select(rd, safeSign * 1e-6, abs(rd) < vec3f(1e-6));
  let invD = 1.0 / safeRd;

  // 先測整個碎塊群的外包圍盒：沒對準碎塊區或被地形擋住的像素直接跳過迴圈
  let groupHit = intersectBoxFast(ro, invD, u.debrisMin.xyz, u.debrisMax.xyz);
  if (groupHit.y < max(groupHit.x, 0.0) || groupHit.x >= currentBestDist) {
    return best;
  }

  for (var i = 0; i < count; i++) {
    let d = debris[i];
    let r = d.posSize.w;
    if (d.info.y < 0.5 || r <= 0.001) { continue; }
    let c = d.posSize.xyz;
    let tHit = intersectBoxFast(ro, invD, c - vec3f(r), c + vec3f(r));
    if (tHit.y >= max(tHit.x, 0.0) && tHit.x > 0.0 && tHit.x < best.dist) {
      best.found = true;
      best.dist = tHit.x;
      best.pos = ro + rd * tHit.x;
      best.id = u32(d.info.x);
      best.isDebris = true;
      let rel = (best.pos - c) / r;
      let a = abs(rel);
      if (a.x > a.y && a.x > a.z) {
        best.normal = vec3f(sign(rel.x), 0.0, 0.0);
        best.edgeDist = (1.0 - max(a.y, a.z)) * 0.5;
      } else if (a.y > a.z) {
        best.normal = vec3f(0.0, sign(rel.y), 0.0);
        best.edgeDist = (1.0 - max(a.x, a.z)) * 0.5;
      } else {
        best.normal = vec3f(0.0, 0.0, sign(rel.z));
        best.edgeDist = (1.0 - max(a.x, a.y)) * 0.5;
      }
    }
  }
  return best;
}

@fragment
fn fs_main(@builtin(position) fragCoord : vec4f) -> @location(0) vec4f {
  let uv = (fragCoord.xy / u.resolution) * 2.0 - 1.0;
  let aspect = u.resolution.x / u.resolution.y;
  let sx = uv.x * aspect;
  let sy = -uv.y;

  let rd = normalize(u.camFwd + sx * u.camRight * 0.65 + sy * u.camUp * 0.65);
  let ro = u.camPos;

  let sunAngle = u.time * 0.15 + 0.6;
  let sunDir = normalize(vec3f(cos(sunAngle) * 0.72, 0.68, sin(sunAngle) * 0.72));

  let skyColor = getSpaceSky(rd, sunDir);
  var color = skyColor;

  var hit = traceVoxels(ro, rd, 28);
  let dHit = traceDebris(ro, rd, hit.dist);
  if (dHit.found) {
    hit = dHit;
  }

  if (hit.found) {
    var albedo = getVoxelColor(hit.id);
    var n = hit.normal;

    if (hit.id != 4u && !hit.isDebris) {
      let cell = floor(hit.pos - n * 0.01);
      let jitter = (hash3(cell) - 0.5) * 0.14;
      albedo = clamp(albedo * (1.0 + jitter), vec3f(0.0), vec3f(1.0));
    }

    var spec = 0.0;
    if (hit.id == 4u && !hit.isDebris && n.y > 0.5) {
      let w1 = sin(hit.pos.x * 1.1 + u.time * 2.2) * cos(hit.pos.z * 0.9 - u.time * 1.7);
      let w2 = sin((hit.pos.x + hit.pos.z) * 0.8 - u.time * 2.8);
      n = normalize(vec3f(w1 * 0.08, 1.0, w2 * 0.08));
      let skyRefl = getSpaceSky(reflect(rd, n), sunDir);
      albedo = mix(albedo, skyRefl, 0.38);
    }

    var shadow = 1.0;
    if (hit.dist < 140.0) {
      let shadowHit = traceVoxels(hit.pos + hit.normal * 0.05, sunDir, 10);
      if (shadowHit.found) {
        shadow = 0.28;
      }
    }

    let ndl = max(dot(n, sunDir), 0.0);
    let hemi = n.y * 0.25 + 0.75;
    let diff = ndl * shadow;

    if (hit.id == 4u) {
      let halfV = normalize(sunDir - rd);
      spec = pow(max(dot(n, halfV), 0.0), 48.0) * 1.1 * shadow;
    }

    var edge : f32;
    if (hit.isDebris) {
      edge = hit.edgeDist;
    } else {
      let f = fract(hit.pos);
      edge = min(min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)), min(f.z, 1.0 - f.z));
    }
    let edgeAO = smoothstep(0.0, 0.06, edge) * 0.15 + 0.85;

    var litColor = albedo * (diff * 0.92 + hemi * 0.30) * edgeAO + vec3f(spec);

    // 動態爆炸火光點光源
    if (u.blast.w > 0.01) {
      let toBlast = u.blast.xyz - hit.pos;
      let bDistSq = dot(toBlast, toBlast);
      let bDist = sqrt(bDistSq);
      let bDir = toBlast / max(bDist, 0.001);
      let bNdl = max(dot(n, bDir), 0.0);
      let atten = u.blast.w / (1.0 + bDistSq * 0.018);
      litColor += albedo * vec3f(1.0, 0.58, 0.18) * (bNdl * 0.8 + 0.2) * atten * 4.5;
    }

    // 遠景大氣霧氣：拉遠起始距離至 220 格、最高濃度 0.45，避免島嶼看起來像半透明
    let fogFactor = clamp((hit.dist - 220.0) / 320.0, 0.0, 0.45);
    color = mix(litColor, skyColor, fogFactor * fogFactor);
  }

  color = color / (color + vec3f(1.0));
  color = pow(color, vec3f(1.0 / 2.2));
  return vec4f(color, 1.0);
}