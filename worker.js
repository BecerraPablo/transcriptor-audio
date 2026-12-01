// Worker: corre Whisper en el navegador con transformers.js
import { pipeline, WhisperTextStreamer, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';

env.allowLocalModels = false;

let asr = null;
let loadedKey = '';

async function getPipe(model, device) {
  const key = model + '|' + device;
  if (asr && loadedKey === key) return asr;
  if (asr) { try { await asr.dispose(); } catch (e) {} asr = null; }
  const dtype = device === 'webgpu'
    ? { encoder_model: 'fp32', decoder_model_merged: 'q4' }
    : { encoder_model: 'q8', decoder_model_merged: 'q8' };
  const files = {};
  asr = await pipeline('automatic-speech-recognition', model, {
    device,
    dtype,
    progress_callback: (p) => {
      if (p.status === 'progress' && p.total) {
        files[p.file] = { loaded: p.loaded, total: p.total };
        let l = 0, t = 0;
        for (const f of Object.values(files)) { l += f.loaded; t += f.total; }
        self.postMessage({ type: 'download', loaded: l, total: t });
      }
    },
  });
  loadedKey = key;
  return asr;
}

self.onmessage = async (e) => {
  const { audio, model, language, device } = e.data;
  try {
    self.postMessage({ type: 'status', text: 'Cargando modelo…' });
    let dev = device;
    let pipe;
    try {
      pipe = await getPipe(model, dev);
    } catch (err) {
      if (dev === 'webgpu') {
        dev = 'wasm';
        self.postMessage({ type: 'status', text: 'WebGPU no disponible, usando CPU…' });
        pipe = await getPipe(model, dev);
      } else throw err;
    }
    self.postMessage({ type: 'status', text: 'Transcribiendo…', device: dev });

    const chunkLen = 30, stride = 5;
    const streamer = new WhisperTextStreamer(pipe.tokenizer, {
      skip_prompt: true,
      callback_function: (txt) => self.postMessage({ type: 'partial', text: txt }),
    });

    const out = await pipe(audio, {
      language: language || null,
      task: 'transcribe',
      chunk_length_s: chunkLen,
      stride_length_s: stride,
      return_timestamps: true,
      streamer,
    });
    self.postMessage({ type: 'done', result: out });
  } catch (err) {
    self.postMessage({ type: 'error', text: String(err && err.message || err) });
  }
};
