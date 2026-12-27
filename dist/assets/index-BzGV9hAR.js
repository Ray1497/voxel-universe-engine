(function(){const t=document.createElement("link").relList;if(t&&t.supports&&t.supports("modulepreload"))return;for(const n of document.querySelectorAll('link[rel="modulepreload"]'))r(n);new MutationObserver(n=>{for(const i of n)if(i.type==="childList")for(const o of i.addedNodes)o.tagName==="LINK"&&o.rel==="modulepreload"&&r(o)}).observe(document,{childList:!0,subtree:!0});function e(n){const i={};return n.integrity&&(i.integrity=n.integrity),n.referrerPolicy&&(i.referrerPolicy=n.referrerPolicy),n.crossOrigin==="use-credentials"?i.credentials="include":n.crossOrigin==="anonymous"?i.credentials="omit":i.credentials="same-origin",i}function r(n){if(n.ep)return;n.ep=!0;const i=e(n);fetch(n.href,i)}})();async function st(s){if(!navigator.gpu)throw new Error("瀏覽器不支援 WebGPU，請使用最新版 Chrome / Edge。");const t=await navigator.gpu.requestAdapter({powerPreference:"high-performance"});if(!t)throw new Error("找不到可用的 GPU Adapter。");const e=await t.requestDevice();e.lost.then(o=>{console.error(`[WebGPU] Device lost (${o.reason}):`,o.message)});const r=s.getContext("webgpu");if(!r)throw new Error("無法取得 WebGPU Canvas Context。");const n=navigator.gpu.getPreferredCanvasFormat(),i=()=>{const o=Math.min(window.devicePixelRatio||1,2),l=Math.max(1,Math.floor(window.innerWidth*o)),f=Math.max(1,Math.floor(window.innerHeight*o));(s.width!==l||s.height!==f)&&(s.width=l,s.height=f,r.configure({device:e,format:n,alphaMode:"opaque"}))};return i(),window.addEventListener("resize",i),{canvas:s,adapter:t,device:e,context:r,format:n,resize:i}}function et(s,t){const e=s.createBuffer({size:t.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});return s.queue.writeBuffer(e,0,t.buffer,t.byteOffset,t.byteLength),e}function it(s,t){return s.createBuffer({size:t,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST})}const x=32,Z=x*x*x,H=8,K=4,W=8,F=4294967295;function R(s,t){let e=Math.imul(s,374761393)+Math.imul(t,668265263);return e=Math.imul(e^e>>>13,1274126177),((e^e>>>16)>>>0)/4294967295}class ot{macroGrid;chunkPool;maxChunks;freeSlots=[];activeCount=0;currentOriginCX=null;currentOriginCZ=null;deltaEdits=new Map;constructor(t=64){this.maxChunks=t,this.macroGrid=new Uint32Array(H*K*W),this.macroGrid.fill(F),this.chunkPool=new Uint32Array(t*Z);for(let e=t-1;e>=0;e--)this.freeSlots.push(e)}get activeChunkCount(){return this.activeCount}get editCount(){return this.deltaEdits.size}getMacroIndex(t,e,r){return t+e*H+r*H*K}clearAll(){this.macroGrid.fill(F),this.freeSlots.length=0;for(let t=this.maxChunks-1;t>=0;t--)this.freeSlots.push(t);this.activeCount=0}getVoxel(t,e,r){const n=t>>5,i=e>>5,o=r>>5;if(n<0||i<0||o<0||n>=H||i>=K||o>=W)return 0;const l=this.macroGrid[this.getMacroIndex(n,i,o)];if(l===F)return 0;const f=t&31,h=e&31,d=r&31;return this.chunkPool[l*Z+f+h*x+d*x*x]}setVoxelInternal(t,e,r,n){const i=t>>5,o=e>>5,l=r>>5;if(i<0||o<0||l<0||i>=H||o>=K||l>=W)return!1;const f=this.getMacroIndex(i,o,l);let h=this.macroGrid[f];if(h===F){if(n===0||this.freeSlots.length===0)return!1;h=this.freeSlots.pop(),this.macroGrid[f]=h,this.activeCount++,this.chunkPool.fill(0,h*Z,(h+1)*Z)}const d=t&31,u=e&31,a=r&31,m=h*Z+d+u*x+a*x*x;return this.chunkPool[m]===n?!1:(this.chunkPool[m]=n,!0)}setVoxel(t,e,r,n){const i=this.setVoxelInternal(t,e,r,n);if(i&&this.currentOriginCX!==null&&this.currentOriginCZ!==null){const o=this.currentOriginCX*x+t,l=this.currentOriginCZ*x+r;this.deltaEdits.set(`${o},${e},${l}`,n)}return i}placeTree(t,e,r,n){for(let o=1;o<=n;o++)this.setVoxelInternal(t,e+o,r,5);const i=e+n;for(let o=-1;o<=2;o++){const l=o===2?1:2;for(let f=-l;f<=l;f++)for(let h=-l;h<=l;h++)Math.abs(h)===2&&Math.abs(f)===2&&o===-1||o===2&&Math.abs(h)+Math.abs(f)>1||this.setVoxelInternal(t+h,i+o,r+f,6)}}streamAround(t,e){if(this.currentOriginCX===t&&this.currentOriginCZ===e)return!1;this.currentOriginCX=t,this.currentOriginCZ=e,this.clearAll();const r=64,n=t*x,i=e*x,o=n+H*x,l=i+W*x,f=Math.floor((n-48)/r),h=Math.floor((o+48)/r),d=Math.floor((i-48)/r),u=Math.floor((l+48)/r);for(let a=d;a<=u;a++)for(let m=f;m<=h;m++){if(R(m,a)>.55)continue;const c=18+Math.floor(R(m+17,a-31)*22),p=14+Math.floor(R(m-53,a+11)*20),y=(R(m+91,a+7)-.5)*20,M=(R(m-13,a-79)-.5)*20,v=6+Math.floor(R(m+3,a+41)*18),w=m*r+r*.5+y,N=a*r+r*.5+M,P=w-n,g=N-i,C=Math.max(0,Math.floor(P-c)),S=Math.min(H*x-1,Math.ceil(P+c)),k=Math.max(0,Math.floor(g-c)),G=Math.min(W*x-1,Math.ceil(g+c));for(let z=k;z<=G;z++)for(let D=C;D<=S;D++){const A=D-P,T=z-g,O=Math.hypot(A,T)/c;if(O>=1)continue;const I=n+D,V=i+z,$=Math.sin(I*.14)*Math.cos(V*.14)*3.5,E=Math.floor((1-O*O)*p+$+v),B=Math.max(2,Math.floor(v-(1-O*O)*6));for(let b=B;b<=E;b++){let L=3;b===E?L=1:b>=E-3&&(L=2),this.setVoxelInternal(D,b,z,L)}if(E<v+2&&v<=12)for(let b=E+1;b<=v+2;b++)this.setVoxelInternal(D,b,z,4);else if(O<.72&&E>=v+3&&R(I*3,V*3)>.968){const b=4+Math.floor(R(I+19,V-23)*3);this.placeTree(D,E,z,b)}}}if(this.deltaEdits.size>0)for(const[a,m]of this.deltaEdits){const c=a.split(","),p=Number(c[0]),y=Number(c[1]),M=Number(c[2]),v=p-n,w=M-i;v>=0&&v<H*x&&w>=0&&w<W*x&&this.setVoxelInternal(v,y,w,m)}return!0}generateArchipelago(){const t=[{cx:128,cz:128,r:42,h:28},{cx:64,cz:76,r:24,h:18},{cx:192,cz:84,r:22,h:22},{cx:180,cz:190,r:26,h:16}];for(const e of t){const r=Math.max(0,e.cx-e.r),n=Math.min(H*x-1,e.cx+e.r),i=Math.max(0,e.cz-e.r),o=Math.min(W*x-1,e.cz+e.r);for(let l=i;l<=o;l++)for(let f=r;f<=n;f++){const h=f-e.cx,d=l-e.cz,u=Math.hypot(h,d)/e.r;if(u>=1)continue;const a=Math.sin(f*.14)*Math.cos(l*.14)*3.5,m=Math.floor((1-u*u)*e.h+a+8),c=Math.max(2,Math.floor(8-(1-u*u)*6));for(let p=c;p<=m;p++){let y=3;p===m?y=1:p>=m-3&&(y=2),this.setVoxelInternal(f,p,l,y)}if(m<10)for(let p=m+1;p<=10;p++)this.setVoxelInternal(f,p,l,4)}}}}const Q=64,rt=8,at=Q*rt*4,ct=4,lt=ct*4;function ht(s){if(typeof SharedArrayBuffer>"u")throw new Error("環境未啟用 SharedArrayBuffer，請確認 coi-serviceworker.js 是否正常載入");return{voxelSab:new SharedArrayBuffer(s*4),debrisSab:new SharedArrayBuffer(at),headerSab:new SharedArrayBuffer(lt)}}const _=1024;function j(s=0,t=0,e=0,r=0n,n=0n,i=0n){return ft({sx:r,sy:n,sz:i,lx:s,ly:t,lz:e})}function ft(s){const t=Math.floor(s.lx/_),e=Math.floor(s.ly/_),r=Math.floor(s.lz/_);return s.sx+=BigInt(t),s.sy+=BigInt(e),s.sz+=BigInt(r),s.lx-=t*_,s.ly-=e*_,s.lz-=r*_,s}function dt(s,t){const e=Number(s.sx-t.sx),r=Number(s.sy-t.sy),n=Number(s.sz-t.sz);return[e*_+(s.lx-t.lx),r*_+(s.ly-t.ly),n*_+(s.lz-t.lz)]}function ut(s){return`S[${s.sx}, ${s.sy}, ${s.sz}] L[${s.lx.toFixed(1)}, ${s.ly.toFixed(1)}, ${s.lz.toFixed(1)}]`}const mt=`struct Uniforms {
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

struct Hit {
  found  : bool,
  id     : u32,
  normal : vec3f,
  pos    : vec3f,
  dist   : f32,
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

  let count = i32(u.debrisCount);
  for (var i = 0; i < count; i++) {
    let d = debris[i];
    if (d.info.y < 0.5) { continue; }
    let c = d.posSize.xyz;
    let r = d.posSize.w;
    let tHit = intersectBox(ro, rd, c - vec3f(r), c + vec3f(r));
    if (tHit.y >= max(tHit.x, 0.0) && tHit.x > 0.0 && tHit.x < best.dist) {
      best.found = true;
      best.dist = tHit.x;
      best.pos = ro + rd * tHit.x;
      best.id = u32(d.info.x);
      let rel = (best.pos - c) / r;
      let a = abs(rel);
      if (a.x > a.y && a.x > a.z) { best.normal = vec3f(sign(rel.x), 0.0, 0.0); }
      else if (a.y > a.z)         { best.normal = vec3f(0.0, sign(rel.y), 0.0); }
      else                        { best.normal = vec3f(0.0, 0.0, sign(rel.z)); }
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

    if (hit.id != 4u) {
      let cell = floor(hit.pos - n * 0.01);
      let jitter = (hash3(cell) - 0.5) * 0.14;
      albedo = clamp(albedo * (1.0 + jitter), vec3f(0.0), vec3f(1.0));
    }

    var spec = 0.0;
    if (hit.id == 4u && n.y > 0.5) {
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

    let f = fract(hit.pos);
    let edge = min(min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)), min(f.z, 1.0 - f.z));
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
}`,U=H*x,Y=K*x,X=W*x,xt=(s,t)=>[s[0]-t[0],s[1]-t[1],s[2]-t[2]],nt=(s,t)=>[s[1]*t[2]-s[2]*t[1],s[2]*t[0]-s[0]*t[2],s[0]*t[1]-s[1]*t[0]],J=s=>{const t=Math.hypot(s[0],s[1],s[2])||1;return[s[0]/t,s[1]/t,s[2]/t]};class pt{gpu;pipeline;bindGroup;uniformBuffer;macroBuffer;chunkPoolBuffer;debrisBuffer;chunks;macroGridShared;chunkPoolShared;debrisGpuData;simHeader;worker;wasmPhysics=null;originCX=0;originCZ=0;islandOrigin=j(0,0,0,1000n,0n,-500n);hudCoordEl=null;lastHudUpdate=0;uniformData=new Float32Array(28);blastPos=[0,0,0];blastIntensity=0;targetOffset=[U*.5,22,X*.5];moveKeys=new Set;lastTime=0;yaw=.7;pitch=.48;dist=260;dragging=!1;moved=!1;lastX=0;lastY=0;downX=0;downY=0;voxelCount;constructor(t){this.gpu=t;const{device:e,format:r,canvas:n}=t,i=document.getElementById("hud"),o=c=>{i&&(i.style.color="#ff6b6b",i.innerHTML+=`<br>[GPU錯誤] ${c}`)};if(i){const c=document.createElement("div");c.style.fontSize="11px",c.style.opacity="0.85",c.style.marginTop="4px",i.appendChild(c),this.hudCoordEl=c}this.chunks=new ot(64),this.chunks.streamAround(this.originCX,this.originCZ),this.voxelCount=U*Y*X;const{voxelSab:l,debrisSab:f,headerSab:h}=ht(16);this.debrisGpuData=new Float32Array(f),this.simHeader=new Int32Array(h);const d=new SharedArrayBuffer(this.chunks.macroGrid.byteLength);this.macroGridShared=new Uint32Array(d),this.macroGridShared.set(this.chunks.macroGrid);const u=new SharedArrayBuffer(this.chunks.chunkPool.byteLength);this.chunkPoolShared=new Uint32Array(u),this.chunkPoolShared.set(this.chunks.chunkPool),this.worker=new Worker(new URL(""+new URL("sim.worker-HU4_OtGT.js",import.meta.url).href,import.meta.url),{type:"module"}),this.worker.postMessage({type:"init",gridSize:4,voxelSab:l,macroGridSab:d,chunkPoolSab:u,debrisSab:f,headerSab:h}),import("./wasm/core_physics.js").then(async c=>{await c.default(),this.wasmPhysics=c,console.log("✅ WASM 載入成功:",c.physics_version())}).catch(c=>{console.warn("WASM 尚未編譯或載入失敗，將略過 FEA 結構崩塌:",c)}),this.macroBuffer=et(e,this.chunks.macroGrid),this.chunkPoolBuffer=et(e,this.chunks.chunkPool),this.uniformBuffer=it(e,this.uniformData.byteLength),this.debrisBuffer=e.createBuffer({size:this.debrisGpuData.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});const m=e.createShaderModule({code:mt});m.getCompilationInfo().then(c=>{for(const p of c.messages)p.type==="error"&&o(`第 ${p.lineNum} 行: ${p.message}`)}),e.pushErrorScope("validation"),this.pipeline=e.createRenderPipeline({layout:"auto",vertex:{module:m,entryPoint:"vs_main"},fragment:{module:m,entryPoint:"fs_main",targets:[{format:r}]},primitive:{topology:"triangle-list"}}),this.bindGroup=e.createBindGroup({layout:this.pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:this.uniformBuffer}},{binding:1,resource:{buffer:this.macroBuffer}},{binding:2,resource:{buffer:this.chunkPoolBuffer}},{binding:3,resource:{buffer:this.debrisBuffer}}]}),e.popErrorScope().then(c=>{c&&o(c.message)}),n.style.cursor="grab",n.addEventListener("pointerdown",c=>{this.dragging=!0,this.moved=!1,this.downX=c.clientX,this.downY=c.clientY,this.lastX=c.clientX,this.lastY=c.clientY,n.style.cursor="grabbing"}),window.addEventListener("pointerup",c=>{this.dragging&&!this.moved&&this.blastAtScreenPos(c.clientX,c.clientY,4),this.dragging=!1,n.style.cursor="grab"}),window.addEventListener("pointermove",c=>{this.dragging&&(Math.hypot(c.clientX-this.downX,c.clientY-this.downY)>6&&(this.moved=!0),this.yaw-=(c.clientX-this.lastX)*.006,this.pitch=Math.max(-1.4,Math.min(1.4,this.pitch+(c.clientY-this.lastY)*.006)),this.lastX=c.clientX,this.lastY=c.clientY)}),n.addEventListener("wheel",c=>{this.dist=Math.max(40,Math.min(480,this.dist+c.deltaY*.25))},{passive:!0}),window.addEventListener("keydown",c=>this.moveKeys.add(c.key.toLowerCase())),window.addEventListener("keyup",c=>this.moveKeys.delete(c.key.toLowerCase())),this.mountMobileControls()}mountMobileControls(){const t=document.createElement("div");t.style.cssText=["position:fixed","right:16px","bottom:24px","display:grid","grid-template-columns:44px 44px 44px","grid-template-rows:44px 44px","gap:6px","z-index:20","user-select:none","touch-action:none"].join(";");const e=(r,n,i,o)=>{const l=document.createElement("button");l.textContent=r,l.style.cssText=[`grid-column:${i}`,`grid-row:${o}`,"background:rgba(12,24,48,0.65)","color:#fff","border:1px solid rgba(120,190,255,0.45)","border-radius:10px","font-size:16px","backdrop-filter:blur(4px)"].join(";");const f=d=>{d.preventDefault(),d.stopPropagation(),this.moveKeys.add(n)},h=d=>{d.preventDefault(),d.stopPropagation(),this.moveKeys.delete(n)};return l.addEventListener("pointerdown",f),l.addEventListener("pointerup",h),l.addEventListener("pointerleave",h),l.addEventListener("pointercancel",h),l};t.appendChild(e("↑","w",2,1)),t.appendChild(e("←","a",1,2)),t.appendChild(e("↓","s",2,2)),t.appendChild(e("→","d",3,2)),document.body.appendChild(t)}syncWorldBuffers(){this.macroGridShared.set(this.chunks.macroGrid),this.chunkPoolShared.set(this.chunks.chunkPool),this.gpu.device.queue.writeBuffer(this.macroBuffer,0,this.chunks.macroGrid.buffer,this.chunks.macroGrid.byteOffset,this.chunks.macroGrid.byteLength),this.gpu.device.queue.writeBuffer(this.chunkPoolBuffer,0,this.chunks.chunkPool.buffer,this.chunks.chunkPool.byteOffset,this.chunks.chunkPool.byteLength)}updateMovementAndStreaming(t){let e=0,r=0,n=0;if((this.moveKeys.has("w")||this.moveKeys.has("arrowup"))&&(e+=1),(this.moveKeys.has("s")||this.moveKeys.has("arrowdown"))&&(e-=1),(this.moveKeys.has("d")||this.moveKeys.has("arrowright"))&&(r+=1),(this.moveKeys.has("a")||this.moveKeys.has("arrowleft"))&&(r-=1),(this.moveKeys.has("e")||this.moveKeys.has(" "))&&(n+=1),(this.moveKeys.has("q")||this.moveKeys.has("shift"))&&(n-=1),e===0&&r===0&&n===0)return;const i=75*t,o=-Math.sin(this.yaw),l=-Math.cos(this.yaw),f=Math.cos(this.yaw),h=-Math.sin(this.yaw);this.targetOffset[0]+=(o*e+f*r)*i,this.targetOffset[2]+=(l*e+h*r)*i,this.targetOffset[1]=Math.max(4,Math.min(96,this.targetOffset[1]+n*i*.6));let d=0,u=0;const a=U*.5;for(;this.targetOffset[0]-a>=x;)this.targetOffset[0]-=x,d+=1;for(;this.targetOffset[0]-a<=-x;)this.targetOffset[0]+=x,d-=1;for(;this.targetOffset[2]-a>=x;)this.targetOffset[2]-=x,u+=1;for(;this.targetOffset[2]-a<=-x;)this.targetOffset[2]+=x,u-=1;(d!==0||u!==0)&&(this.originCX+=d,this.originCZ+=u,this.islandOrigin=j(0,0,0,1000n+BigInt(this.originCX),0n,-500n+BigInt(this.originCZ)),this.chunks.streamAround(this.originCX,this.originCZ)&&this.syncWorldBuffers())}getCameraBasis(){const t=this.targetOffset,e=[t[0]+Math.cos(this.pitch)*Math.sin(this.yaw)*this.dist,t[1]+Math.sin(this.pitch)*this.dist,t[2]+Math.cos(this.pitch)*Math.cos(this.yaw)*this.dist],r=j(this.islandOrigin.lx+e[0],this.islandOrigin.ly+e[1],this.islandOrigin.lz+e[2],this.islandOrigin.sx,this.islandOrigin.sy,this.islandOrigin.sz),n=dt(r,this.islandOrigin),i=J(xt(t,n)),o=J(nt(i,[0,1,0])),l=nt(o,i);return{camPos:n,camFwd:i,camRight:o,camUp:l,cameraWorld:r}}raycastVoxel(t,e,r=384){const n=[U,Y,X],i=e.map(g=>1/(Math.abs(g)<1e-6?1e-6:g));let o=-1/0,l=1/0;for(let g=0;g<3;g++){const C=(0-t[g])*i[g],S=(n[g]-t[g])*i[g];o=Math.max(o,Math.min(C,S)),l=Math.min(l,Math.max(C,S))}if(l<Math.max(o,0))return null;const f=Math.max(o,0)+1e-4,h=[t[0]+e[0]*f,t[1]+e[1]*f,t[2]+e[2]*f];let d=Math.floor(Math.max(0,Math.min(U-.001,h[0]))),u=Math.floor(Math.max(0,Math.min(Y-.001,h[1]))),a=Math.floor(Math.max(0,Math.min(X-.001,h[2])));const m=e[0]<0?-1:1,c=e[1]<0?-1:1,p=e[2]<0?-1:1,y=Math.abs(1/Math.max(Math.abs(e[0]),1e-6)),M=Math.abs(1/Math.max(Math.abs(e[1]),1e-6)),v=Math.abs(1/Math.max(Math.abs(e[2]),1e-6));let w=(e[0]<0?h[0]-d:d+1-h[0])*y,N=(e[1]<0?h[1]-u:u+1-h[1])*M,P=(e[2]<0?h[2]-a:a+1-h[2])*v;for(let g=0;g<r&&!(d<0||u<0||a<0||d>=U||u>=Y||a>=X);g++){if(this.chunks.getVoxel(d,u,a)!==0)return[d,u,a];w<N?w<P?(w+=y,d+=m):(P+=v,a+=p):N<P?(N+=M,u+=c):(P+=v,a+=p)}return null}blastAtScreenPos(t,e,r){const n=this.gpu.canvas.getBoundingClientRect(),i=(t-n.left)/n.width*2-1,o=(e-n.top)/n.height*2-1,l=n.width/n.height,f=i*l,h=-o,{camPos:d,camFwd:u,camRight:a,camUp:m}=this.getCameraBasis(),c=J([u[0]+f*a[0]*.65+h*m[0]*.65,u[1]+f*a[1]*.65+h*m[1]*.65,u[2]+f*a[2]*.65+h*m[2]*.65]),p=this.raycastVoxel(d,c,384);if(!p)return;const[y,M,v]=p;this.blastPos=[y+.5,M+.5,v+.5],this.blastIntensity=1;const w=Math.ceil(r),N=r*r;let P=!1;const g=[];for(let C=Math.max(0,v-w);C<=Math.min(X-1,v+w);C++)for(let S=Math.max(0,M-w);S<=Math.min(Y-1,M+w);S++)for(let k=Math.max(0,y-w);k<=Math.min(U-1,y+w);k++){const G=k-y,z=S-M,D=C-v;if(G*G+z*z+D*D<=N){const A=this.chunks.getVoxel(k,S,C);if(A!==0&&(this.chunks.setVoxel(k,S,C,0),P=!0,g.length<Q&&Math.random()<.6)){const T=Math.hypot(G,z,D)||1;g.push({x:k+.5,y:S+.5,z:C+.5,vx:G/T*(5+Math.random()*8)+(Math.random()-.5)*4,vy:Math.max(3,z/T*8+8+Math.random()*6),vz:D/T*(5+Math.random()*8)+(Math.random()-.5)*4,size:.4+Math.random()*.3,id:A,life:2.5+Math.random()*2})}}}if(P&&this.wasmPhysics){const k=Math.max(0,y-12),G=Math.min(U-1,y+12),z=Math.max(0,M-4),D=Math.min(Y-1,M+28),A=Math.max(0,v-12),T=Math.min(X-1,v+12),O=G-k+1,I=D-z+1,V=T-A+1,$=new Uint32Array(O*I*V);for(let B=0;B<V;B++)for(let b=0;b<I;b++)for(let L=0;L<O;L++)$[L+b*O+B*O*I]=this.chunks.getVoxel(k+L,z+b,A+B);const E=this.wasmPhysics.analyze_collapse($,O,I,V,6);for(let B=0;B<E.length;B+=3){const b=k+E[B],L=z+E[B+1],q=A+E[B+2],tt=this.chunks.getVoxel(b,L,q);tt!==0&&(this.chunks.setVoxel(b,L,q,0),g.length<Q&&g.push({x:b+.5,y:L+.5,z:q+.5,vx:(Math.random()-.5)*3.5,vy:1.5+Math.random()*2.5,vz:(Math.random()-.5)*3.5,size:.45,id:tt,life:2.8+Math.random()*1.5}))}}P&&this.syncWorldBuffers(),g.length>0&&this.worker.postMessage({type:"spawn",particles:g})}render(t){const e=this.lastTime>0?Math.min(.1,t-this.lastTime):.016;this.lastTime=t,this.updateMovementAndStreaming(e);const{device:r,context:n,canvas:i}=this.gpu,{camPos:o,camFwd:l,camRight:f,camUp:h,cameraWorld:d}=this.getCameraBasis();if(this.hudCoordEl&&t-this.lastHudUpdate>.1){this.lastHudUpdate=t;const p=Atomics.load(this.simHeader,1),y=this.wasmPhysics?"WASM:ON":"WASM:OFF";this.hudCoordEl.textContent=`${ut(d)} | Chunks: ${this.chunks.activeChunkCount}/${this.chunks.maxChunks} | Tick: ${p} | ${y}`}const u=Atomics.load(this.simHeader,0);r.queue.writeBuffer(this.debrisBuffer,0,this.debrisGpuData.buffer,this.debrisGpuData.byteOffset,this.debrisGpuData.byteLength),this.blastIntensity>0&&(this.blastIntensity=Math.max(0,this.blastIntensity-.06));const a=this.uniformData;a[0]=i.width,a[1]=i.height,a[2]=t,a[3]=u,a[4]=o[0],a[5]=o[1],a[6]=o[2],a[8]=f[0],a[9]=f[1],a[10]=f[2],a[12]=h[0],a[13]=h[1],a[14]=h[2],a[16]=l[0],a[17]=l[1],a[18]=l[2],a[20]=U,a[21]=Y,a[22]=X,a[24]=this.blastPos[0],a[25]=this.blastPos[1],a[26]=this.blastPos[2],a[27]=this.blastIntensity,r.queue.writeBuffer(this.uniformBuffer,0,a);const m=r.createCommandEncoder(),c=m.beginRenderPass({colorAttachments:[{view:n.getCurrentTexture().createView(),loadOp:"clear",storeOp:"store",clearValue:{r:.04,g:.06,b:.12,a:1}}]});c.setPipeline(this.pipeline),c.setBindGroup(0,this.bindGroup),c.draw(3),c.end(),r.queue.submit([m.finish()])}}async function yt(){const s=document.getElementById("hud"),t=document.getElementById("canvas")??document.querySelector("canvas");if(!t){s&&(s.textContent="找不到 #canvas 元素");return}let e=1;const r=.55,n=1,i=()=>{const l=Math.min(window.devicePixelRatio||1,2)*e;t.width=Math.max(1,Math.floor(window.innerWidth*l)),t.height=Math.max(1,Math.floor(window.innerHeight*l)),t.style.width=`${window.innerWidth}px`,t.style.height=`${window.innerHeight}px`};i(),window.addEventListener("resize",i);try{const o=await st(t);o.context.configure({device:o.device,format:o.format,alphaMode:"opaque"});const l=new pt(o),f=typeof SharedArrayBuffer<"u";let h=0,d=performance.now(),u=0,a=0;const m=document.createElement("div");s&&s.prepend(m);const c=()=>{const y=o.adapter?.info?.vendor||"WebGPU",M=Math.round(e*100);m.innerHTML=["[WebGPU + WGSL 零依賴光線追蹤微體素]",`GPU: ${y} | SAB: ${f?"✅":"❌"} | RES: ${M}%`,`體素: 256×128×256 (${l.voxelCount.toLocaleString()}) | FPS: ${u}`,"操作: 拖曳旋轉視角 | 滾輪縮放 | 點擊炸毀"].join("<br>")};c();const p=y=>{try{h++,y-d>=600&&(u=Math.round(h*1e3/(y-d)),h=0,d=y,u>0&&u<24&&e>r?(e=Math.max(r,Math.round((e-.1)*100)/100),a=0,i()):u>=45&&e<n?(a++,a>=2&&(e=Math.min(n,Math.round((e+.05)*100)/100),a=0,i())):a=0,c()),l.render(y*.001),requestAnimationFrame(p)}catch(M){s&&(s.style.color="#ff6b6b",s.innerHTML+=`<br>[渲染中斷] ${M instanceof Error?M.message:String(M)}`)}};requestAnimationFrame(p)}catch(o){console.error(o),s&&(s.style.color="#ff6b6b",s.textContent=`初始化失敗：${o instanceof Error?o.message:String(o)}`)}}yt();
