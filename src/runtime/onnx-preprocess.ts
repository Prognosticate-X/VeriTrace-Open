import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { loadHfTokenizer } from './hf-tokenizer.js';
import type { OnnxTensorDescriptor } from './onnx-session.js';

export interface EncodedTextTensors {
  feeds: Record<string, OnnxTensorDescriptor>;
  tokenCount: number;
  truncated: boolean;
}

/**
 * Resolves the tokenizer.json file for a given ONNX model path.
 * Prefers model-specific `<model>.tokenizer.json` to prevent collisions when
 * multiple text models share a directory, falling back to sibling `tokenizer.json`.
 */
export function resolveTokenizerJsonPath(modelPath: string): string | null {
  const sidecarPath = `${modelPath.replace(/\.onnx$/i, '')}.tokenizer.json`;
  if (existsSync(sidecarPath)) return sidecarPath;
  const siblingPath = join(dirname(modelPath), 'tokenizer.json');
  if (existsSync(siblingPath)) return siblingPath;
  return null;
}

/**
 * Tokenizes text using the pure-TS Hugging Face `tokenizer.json` engine
 * (WordPiece / ByteLevel BPE / Unigram Viterbi DP).
 * Preserves the trailing [SEP] / </s> token when truncating (critical for Desklib DeBERTa-v3-large).
 */
export async function encodeTextForOnnx(
  text: string,
  modelPath: string,
  maxLength = 512,
): Promise<EncodedTextTensors | null> {
  const tokenizerPath = resolveTokenizerJsonPath(modelPath);
  if (!tokenizerPath) return null;
  const tokenizer = await loadHfTokenizer(tokenizerPath);
  if (!tokenizer) return null;

  const { inputIds: ids, truncated } = tokenizer.encode(text, maxLength);
  const seqLen = ids.length;
  const inputIds = new BigInt64Array(seqLen);
  const attentionMask = new BigInt64Array(seqLen);
  for (let i = 0; i < seqLen; i++) {
    inputIds[i] = BigInt(ids[i]);
    attentionMask[i] = 1n;
  }

  return {
    feeds: {
      input_ids: { type: 'int64', data: inputIds, dims: [1, seqLen] },
      attention_mask: { type: 'int64', data: attentionMask, dims: [1, seqLen] },
    },
    tokenCount: seqLen,
    truncated,
  };
}

/**
 * Converts single-logit or 2-class ONNX classifier output logits into AI probability in [0, 1].
 * Optionally applies post-hoc Platt scaling: divides logits by T > 0 and adds logitBias to the AI logit.
 */
export function logitsToAiProbability(
  logits: Float32Array | number[] | BigInt64Array | Int32Array | Uint8Array,
  temperature = 1.0,
  logitBias = 0.0,
): number | null {
  const arr: number[] = [];
  for (let i = 0; i < logits.length; i++) {
    arr.push(Number(logits[i]));
  }
  if (arr.length === 0 || arr.some((v) => !Number.isFinite(v))) return null;

  const t = temperature > 0 && Number.isFinite(temperature) ? temperature : 1.0;
  const b = Number.isFinite(logitBias) ? logitBias : 0.0;

  if (arr.length === 1) {
    const p = 1 / (1 + Math.exp(-(arr[0] / t + b)));
    return Number(Math.min(0.9999, Math.max(0.0001, p)).toFixed(4));
  }

  // 2-class softmax: index 1 = AI/fake class (mathematically equals sigmoid((arr[1]-arr[0])/t + b))
  const l0 = arr[0] / t;
  const l1 = arr[1] / t + b;
  const maxVal = Math.max(l0, l1);
  const e0 = Math.exp(l0 - maxVal);
  const e1 = Math.exp(l1 - maxVal);
  const p = e1 / (e0 + e1);
  return Number(Math.min(0.9999, Math.max(0.0001, p)).toFixed(4));
}

export interface ImageNormalizeOptions {
  targetSize: number;
  mean?: [number, number, number];
  std?: [number, number, number];
}

/**
 * Converts raw interleaved RGB bytes (targetSize * targetSize * 3) into normalized NCHW Float32Array.
 */
export function buildImageNchwTensor(
  rgbBytes: Uint8Array,
  options: ImageNormalizeOptions,
): OnnxTensorDescriptor {
  const { targetSize } = options;
  const mean = options.mean ?? [0.485, 0.456, 0.406];
  const std = options.std ?? [0.229, 0.224, 0.225];
  const planeSize = targetSize * targetSize;
  const out = new Float32Array(3 * planeSize);

  for (let i = 0; i < planeSize; i++) {
    const r = (rgbBytes[i * 3] ?? 0) / 255;
    const g = (rgbBytes[i * 3 + 1] ?? 0) / 255;
    const b = (rgbBytes[i * 3 + 2] ?? 0) / 255;
    out[i] = (r - mean[0]) / std[0];
    out[planeSize + i] = (g - mean[1]) / std[1];
    out[2 * planeSize + i] = (b - mean[2]) / std[2];
  }

  return {
    type: 'float32',
    data: out,
    dims: [1, 3, targetSize, targetSize],
  };
}

/**
 * Dynamically decodes and resizes an image buffer to RGB using optional `sharp` (zero-compile optional).
 * Returns null gracefully when `sharp` is not installed.
 */
export async function tryDecodeImageToRgb(
  buffer: Buffer,
  targetSize: number,
): Promise<Uint8Array | null> {
  try {
    const modName = 'sharp';
    const mod = (await import(modName)) as {
      default?: (buf: Buffer) => {
        resize(w: number, h: number, opts: { fit: string }): {
          removeAlpha(): {
            raw(): { toBuffer(): Promise<Buffer> };
          };
        };
      };
    };
    const sharpFn = mod.default;
    if (typeof sharpFn !== 'function') return null;
    const rawBuf = await sharpFn(buffer)
      .resize(targetSize, targetSize, { fit: 'cover' })
      .removeAlpha()
      .raw()
      .toBuffer();
    return new Uint8Array(rawBuf);
  } catch {
    return null;
  }
}
