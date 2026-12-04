// 기기 안 음성 인식 작업자. 녹음은 이 기기 밖으로 나가지 않는다.
// 모델 파일만 처음 한 번 Hugging Face에서 내려받아 브라우저에 저장한다.
import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";
import { segmentSpeech, collapseRepeats } from "./stt-seg.js";

env.allowLocalModels = false;

const MODELS = {
  moon: { id: "onnx-community/moonshine-tiny-ko-ONNX", kind: "moonshine" },
  whisper: { id: "onnx-community/whisper-base", kind: "whisper" },
};
const loaded = {};

async function load(key, jobId) {
  if (loaded[key]) return loaded[key];
  const m = MODELS[key]; if (!m) throw new Error("알 수 없는 모델: " + key);
  const files = {};
  const progress_callback = d => {
    if (d && d.status === "progress" && d.file && d.total) {
      files[d.file] = [d.loaded || 0, d.total];
      let a = 0, b = 0; for (const k in files) { a += files[k][0]; b += files[k][1]; }
      postMessage({ type: "dl", id: jobId, pct: b ? Math.round(a / b * 100) : 0, mb: Math.round(b / 1048576) });
    }
  };
  let lastErr = null;
  for (const dtype of ["q8", "fp32"]) {
    try {
      const tr = await pipeline("automatic-speech-recognition", m.id, { device: "wasm", dtype, progress_callback });
      loaded[key] = { tr, kind: m.kind, dtype };
      return loaded[key];
    } catch (e) { lastErr = e; }
  }
  throw lastErr || new Error("모델을 불러오지 못했습니다");
}

self.onmessage = async e => {
  const { type, id, model, pcm } = e.data || {};
  if (type !== "run") return;
  try {
    postMessage({ type: "status", id, text: "음성 인식 모델을 준비하는 중입니다." });
    const t0 = performance.now();
    const { tr, kind, dtype } = await load(model, id);
    const tLoad = performance.now();
    const sr = 16000, segs = segmentSpeech(pcm, sr);
    if (!segs.length) { postMessage({ type: "done", id, text: "", ms: 0, loadMs: Math.round(tLoad - t0), segs: 0, dtype }); return; }
    const parts = [];
    for (let i = 0; i < segs.length; i++) {
      postMessage({ type: "seg", id, done: i, total: segs.length });
      const clip = pcm.subarray(segs[i][0], segs[i][1]), sec = clip.length / sr;
      // 모델 안내에 따라 초당 예상 토큰 수로 출력 길이를 제한해 반복 오류를 막는다
      const out = kind === "moonshine"
        ? await tr(clip, { max_new_tokens: Math.max(8, Math.ceil(sec * 13)) })
        : await tr(clip, { language: "korean", task: "transcribe" });
      const t = (out && out.text ? out.text : "").trim();
      if (t) parts.push(t);
    }
    postMessage({ type: "done", id, text: collapseRepeats(parts.join(" ")), ms: Math.round(performance.now() - tLoad), loadMs: Math.round(tLoad - t0), segs: segs.length, dtype });
  } catch (err) {
    postMessage({ type: "error", id, message: String(err && err.message || err).slice(0, 300) });
  }
};
