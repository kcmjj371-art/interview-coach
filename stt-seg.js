// 녹음(16kHz 단일 채널)을 멈춤 지점에서 잘라 음성 인식에 넣기 좋은 길이의 구간으로 나눈다.
// 반환값: [[시작 표본, 끝 표본], ...]
export function segmentSpeech(pcm, sr, opt = {}) {
  const target = opt.target ?? 12;   // 이 길이를 넘으면 다음 멈춤에서 끊는다(초)
  const hardMax = opt.hardMax ?? 22; // 멈춤이 없어도 이 길이에서는 강제로 끊는다(초)
  const pad = opt.pad ?? 0.2;        // 구간 앞뒤 여유(초)
  const hop = Math.floor(sr * 0.02), n = Math.floor(pcm.length / hop);
  if (n < 10) return [];
  const db = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0; const o = i * hop;
    for (let k = 0; k < hop; k++) { const v = pcm[o + k]; s += v * v; }
    db[i] = 20 * Math.log10(Math.sqrt(s / hop) + 1e-7);
  }
  const sorted = Array.from(db).sort((a, b) => a - b);
  const floor = sorted[Math.floor(n * 0.1)], top = sorted[Math.floor(n * 0.95)], span = top - floor;
  if (span < 6) return [];
  const thr = floor + Math.max(8, span * 0.35);
  // 말소리 구간 찾기
  const regs = []; let st = -1;
  for (let i = 0; i < n; i++) {
    const v = db[i] > thr;
    if (v && st < 0) st = i;
    if (!v && st >= 0) { regs.push([st, i]); st = -1; }
  }
  if (st >= 0) regs.push([st, n]);
  // 0.3초 미만의 끊김은 이어 붙이고, 0.1초 미만의 소리는 버린다
  const merged = [];
  for (const r of regs) {
    const last = merged[merged.length - 1];
    if (last && (r[0] - last[1]) * 0.02 < 0.3) last[1] = r[1]; else merged.push([r[0], r[1]]);
  }
  const speech = merged.filter(r => (r[1] - r[0]) * 0.02 >= 0.1);
  if (!speech.length) return [];
  // 멈춤 없이 너무 긴 구간은 소리가 가장 작은 지점에서 나눈다
  const pieces = [];
  for (const r of speech) {
    let a = r[0];
    while ((r[1] - a) * 0.02 > hardMax) {
      const lo = a + Math.floor(target / 0.02), hi = a + Math.floor(hardMax / 0.02);
      let best = lo, bv = Infinity;
      for (let i = lo; i < hi; i++) if (db[i] < bv) { bv = db[i]; best = i; }
      pieces.push([a, best]); a = best;
    }
    pieces.push([a, r[1]]);
  }
  // 가까운 구간끼리 묶어 target 길이 안팎의 덩어리로 만든다
  const groups = []; let cur = null;
  for (const p of pieces) {
    if (!cur) { cur = [p[0], p[1]]; continue; }
    const gap = (p[0] - cur[1]) * 0.02, len = (p[1] - cur[0]) * 0.02, curLen = (cur[1] - cur[0]) * 0.02;
    if (len <= target || (curLen < 2 && len <= hardMax && gap < 1.5)) cur[1] = p[1];
    else { groups.push(cur); cur = [p[0], p[1]]; }
  }
  if (cur) groups.push(cur);
  // 1.5초 미만의 짧은 덩어리는 앞 덩어리에 붙인다(잘린 짧은 소리는 오인식이 심함)
  const out = [];
  for (const g of groups) {
    const last = out[out.length - 1];
    if (last && (g[1] - g[0]) * 0.02 < 1.5 && (g[1] - last[0]) * 0.02 <= hardMax + 4) last[1] = g[1];
    else out.push(g);
  }
  const padF = Math.round(pad / 0.02);
  return out.map((g, i) => {
    const prevEnd = i > 0 ? out[i - 1][1] : 0, nextStart = i + 1 < out.length ? out[i + 1][0] : n;
    const a = Math.max(prevEnd, g[0] - padF, 0), b = Math.min(nextStart, g[1] + padF, n);
    return [a * hop, Math.min(pcm.length, b * hop)];
  }).filter(s => s[1] - s[0] >= sr * 0.4);
}

// 같은 낱말이 잇달아 여러 번 반복되는 인식 오류를 줄인다
export function collapseRepeats(text) {
  const w = text.trim().split(/\s+/); const out = []; let run = 0;
  for (const t of w) {
    if (out.length && out[out.length - 1] === t) { run++; if (run >= 2) continue; } else run = 0;
    out.push(t);
  }
  return out.join(" ");
}
