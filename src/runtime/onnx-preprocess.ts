import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import type { OnnxTensorDescriptor } from './onnx-session.js';

interface HfTokenizerJson {
  model?: {
    type?: string;
    vocab?: Record<string, number> | Array<[string, number]>;
    unk_token?: string;
  };
  added_tokens?: Array<{
    id: number;
    content: string;
    special?: boolean;
  }>;
}

export interface EncodedTextTensors {
  feeds: Record<string, OnnxTensorDescriptor>;
  tokenCount: number;
  truncated: boolean;
}

/**
 * Loads a Hugging Face `tokenizer.json` vocabulary map (supports WordPiece, BPE, and Unigram formats).
 */
async function loadVocabFromTokenizerJson(tokenizerPath: string): Promise<{
  vocab: Map<string, number>;
  clsId: number;
  sepId: number;
  unkId: number;
} | null> {
  if (!existsSync(tokenizerPath)) return null;
  try {
    const raw = await readFile(tokenizerPath, 'utf8');
    const parsed = JSON.parse(raw) as HfTokenizerJson;
    const vocab = new Map<string, number>();

    const rawVocab = parsed.model?.vocab;
    if (Array.isArray(rawVocab)) {
      for (let i = 0; i < rawVocab.length; i++) {
        const entry = rawVocab[i];
        if (Array.isArray(entry) && typeof entry[0] === 'string') {
          vocab.set(entry[0], i);
        }
      }
    } else if (rawVocab && typeof rawVocab === 'object') {
      for (const [tok, id] of Object.entries(rawVocab)) {
        if (typeof id === 'number') vocab.set(tok, id);
      }
    }

    if (Array.isArray(parsed.added_tokens)) {
      for (const t of parsed.added_tokens) {
        if (typeof t.content === 'string' && typeof t.id === 'number') {
          vocab.set(t.content, t.id);
        }
      }
    }

    if (vocab.size === 0) return null;

    const clsId =
      vocab.get('[CLS]') ?? vocab.get('<s>') ?? vocab.get('<cls>') ?? 1;
    const sepId =
      vocab.get('[SEP]') ?? vocab.get('</s>') ?? vocab.get('<sep>') ?? 2;
    const unkId =
      vocab.get(parsed.model?.unk_token ?? '[UNK]') ??
      vocab.get('[UNK]') ??
      vocab.get('<unk>') ??
      0;

    return { vocab, clsId, sepId, unkId };
  } catch {
    return null;
  }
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
 * Pure-TS lightweight tokenizer for Hugging Face ONNX text classifiers (DeBERTa / RoBERTa / BERT).
 * Preserves the trailing [SEP] / </s> token when truncating (critical for Desklib DeBERTa-v3-large).
 */
export async function encodeTextForOnnx(
  text: string,
  modelPath: string,
  maxLength = 512,
): Promise<EncodedTextTensors | null> {
  const tokenizerPath = resolveTokenizerJsonPath(modelPath);
  if (!tokenizerPath) return null;
  const loaded = await loadVocabFromTokenizerJson(tokenizerPath);
  if (!loaded) return null;

  const { vocab, clsId, sepId, unkId } = loaded;
  const rawTokens =
    text.match(/[A-Za-z0-9']+|[.,!?;:，。！？；：]|[\u4e00-\u9fff]/g) ?? [];

  const ids: number[] = [clsId];
  const maxContentTokens = Math.max(2, maxLength - 2);
  let truncated = false;

  for (const tok of rawTokens) {
    if (ids.length - 1 >= maxContentTokens) {
      truncated = true;
      break;
    }
    const candidates = [
      tok,
      tok.toLowerCase(),
      `▁${tok}`,
      `▁${tok.toLowerCase()}`,
      `Ġ${tok}`,
      `Ġ${tok.toLowerCase()}`,
    ];
    let matchedId: number | undefined;
    for (const c of candidates) {
      const id = vocab.get(c);
      if (id !== undefined) {
        matchedId = id;
        break;
      }
    }
    ids.push(matchedId ?? unkId);
  }

  // Always append trailing [SEP] / </s>
  ids.push(sepId);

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
 */
export function logitsToAiProbability(
  logits: Float32Array | number[] | BigInt64Array | Int32Array | Uint8Array,
): number | null {
  const arr: number[] = [];
  for (let i = 0; i < logits.length; i++) {
    arr.push(Number(logits[i]));
  }
  if (arr.length === 0 || arr.some((v) => !Number.isFinite(v))) return null;

  if (arr.length === 1) {
    const p = 1 / (1 + Math.exp(-arr[0]));
    return Number(Math.min(0.9999, Math.max(0.0001, p)).toFixed(4));
  }

  // 2-class softmax: index 1 = AI/fake class
  const maxVal = Math.max(arr[0], arr[1]);
  const e0 = Math.exp(arr[0] - maxVal);
  const e1 = Math.exp(arr[1] - maxVal);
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
