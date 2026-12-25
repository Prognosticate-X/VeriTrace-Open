import { existsSync } from 'node:fs';
import { readFile, stat } from 'node:fs/promises';

export interface EncodedSequence {
  inputIds: number[];
  attentionMask: number[];
  truncated: boolean;
}

interface HfAddedToken {
  id: number;
  content: string;
  special?: boolean;
}

interface HfNormalizerNode {
  type?: string;
  clean_text?: boolean;
  handle_chinese_chars?: boolean;
  strip_accents?: boolean | null;
  lowercase?: boolean;
  strip_left?: boolean;
  strip_right?: boolean;
  pattern?: { String?: string; Regex?: string };
  content?: string;
  normalizers?: HfNormalizerNode[];
}

interface HfPreTokenizerNode {
  type?: string;
  add_prefix_space?: boolean;
  replacement?: string;
  prepend_scheme?: 'always' | 'first' | 'never';
  split?: boolean;
  pretokenizers?: HfPreTokenizerNode[];
}

interface HfPostProcessor {
  type?: string;
  cls?: [string, number];
  sep?: [string, number];
  single?: Array<{ SpecialToken?: { id: string } }>;
  special_tokens?: Record<string, { id?: string; ids?: number[] }>;
}

interface HfTokenizerJson {
  model?: {
    type?: string;
    vocab?: Record<string, number> | Array<[string, number]>;
    merges?: Array<string | [string, string]>;
    unk_token?: string;
    unk_id?: number;
    continuing_subword_prefix?: string;
    max_input_chars_per_word?: number;
    fuse_unk?: boolean;
  };
  normalizer?: HfNormalizerNode | null;
  pre_tokenizer?: HfPreTokenizerNode | null;
  post_processor?: HfPostProcessor | null;
  added_tokens?: HfAddedToken[];
}

const MAX_CACHE_SIZE = 8;
const tokenizerCache = new Map<string, HfTokenizer>();

// Standard GPT-2 / RoBERTa byte-to-unicode bijection (256 entries)
const BYTE_TO_UNICODE: string[] = (() => {
  const bs: number[] = [];
  for (let b = 33; b <= 126; b++) bs.push(b); // '!'..'~'
  for (let b = 161; b <= 172; b++) bs.push(b); // '¡'..'¬'
  for (let b = 174; b <= 255; b++) bs.push(b); // '®'..'ÿ'
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const table = new Array<string>(256);
  for (let i = 0; i < bs.length; i++) {
    table[bs[i]] = String.fromCharCode(cs[i]);
  }
  return table;
})();

const GPT2_PRETOKENIZE_RE =
  /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

const UTF8_ENCODER = new TextEncoder();

function isWhitespace(ch: string): boolean {
  if (ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r') return true;
  return /\s/u.test(ch);
}

function isControl(ch: string): boolean {
  if (ch === '\t' || ch === '\n' || ch === '\r') return false;
  const cp = ch.codePointAt(0) ?? 0;
  if (cp <= 0x1f || (cp >= 0x7f && cp <= 0x9f)) return true;
  return /\p{C}/u.test(ch);
}

function isChineseChar(cp: number): boolean {
  return (
    (cp >= 0x4e00 && cp <= 0x9fff) ||
    (cp >= 0x3400 && cp <= 0x4dbf) ||
    (cp >= 0x20000 && cp <= 0x2a6df) ||
    (cp >= 0x2a700 && cp <= 0x2b73f) ||
    (cp >= 0x2b740 && cp <= 0x2b81f) ||
    (cp >= 0x2b820 && cp <= 0x2ceaf) ||
    (cp >= 0xf900 && cp <= 0xfaff) ||
    (cp >= 0x2f800 && cp <= 0x2fa1f)
  );
}

function isBertPunctuation(ch: string): boolean {
  const cp = ch.codePointAt(0) ?? 0;
  if (
    (cp >= 33 && cp <= 47) ||
    (cp >= 58 && cp <= 64) ||
    (cp >= 91 && cp <= 96) ||
    (cp >= 123 && cp <= 126)
  ) {
    return true;
  }
  return /\p{P}/u.test(ch);
}

function flattenNormalizers(node: HfNormalizerNode | null | undefined): HfNormalizerNode[] {
  if (!node) return [];
  if (node.type === 'Sequence' && Array.isArray(node.normalizers)) {
    return node.normalizers.flatMap(flattenNormalizers);
  }
  return [node];
}

function flattenPreTokenizers(node: HfPreTokenizerNode | null | undefined): HfPreTokenizerNode[] {
  if (!node) return [];
  if (node.type === 'Sequence' && Array.isArray(node.pretokenizers)) {
    return node.pretokenizers.flatMap(flattenPreTokenizers);
  }
  return [node];
}

function extractSpecialTokens(
  parsed: HfTokenizerJson,
  vocab: Map<string, number>,
): { clsId: number; sepId: number; unkId: number } {
  let clsId: number | undefined;
  let sepId: number | undefined;

  const pp = parsed.post_processor;
  if (pp?.type === 'RobertaProcessing') {
    if (Array.isArray(pp.cls) && typeof pp.cls[1] === 'number') clsId = pp.cls[1];
    if (Array.isArray(pp.sep) && typeof pp.sep[1] === 'number') sepId = pp.sep[1];
  } else if (pp?.type === 'TemplateProcessing' && pp.special_tokens) {
    const clsEntry = pp.special_tokens['[CLS]'] ?? pp.special_tokens['<s>'];
    const sepEntry = pp.special_tokens['[SEP]'] ?? pp.special_tokens['</s>'];
    if (clsEntry?.ids?.length) clsId = clsEntry.ids[0];
    if (sepEntry?.ids?.length) sepId = sepEntry.ids[0];
    if ((clsId === undefined || sepId === undefined) && Array.isArray(pp.single)) {
      const ids = pp.single
        .map((item) => item.SpecialToken?.id)
        .filter((id): id is string => typeof id === 'string')
        .map((name) => pp.special_tokens?.[name]?.ids?.[0])
        .filter((id): id is number => typeof id === 'number');
      if (clsId === undefined && ids.length >= 1) clsId = ids[0];
      if (sepId === undefined && ids.length >= 2) sepId = ids[ids.length - 1];
    }
  }

  clsId =
    clsId ?? vocab.get('[CLS]') ?? vocab.get('<s>') ?? vocab.get('<cls>') ?? 1;
  sepId =
    sepId ?? vocab.get('[SEP]') ?? vocab.get('</s>') ?? vocab.get('<sep>') ?? 2;

  let unkId: number | undefined;
  if (typeof parsed.model?.unk_id === 'number') {
    unkId = parsed.model.unk_id;
  } else if (typeof parsed.model?.unk_token === 'string') {
    unkId = vocab.get(parsed.model.unk_token);
  }
  unkId = unkId ?? vocab.get('[UNK]') ?? vocab.get('<unk>') ?? 0;

  return { clsId, sepId, unkId };
}

function splitBertWord(word: string): string[] {
  const out: string[] = [];
  let buf = '';
  for (const ch of word) {
    if (isBertPunctuation(ch)) {
      if (buf) {
        out.push(buf);
        buf = '';
      }
      out.push(ch);
    } else {
      buf += ch;
    }
  }
  if (buf) out.push(buf);
  return out;
}

function runBertNormalizer(text: string, norm: HfNormalizerNode | undefined): string {
  const cleanText = norm?.clean_text ?? true;
  const handleChinese = norm?.handle_chinese_chars ?? true;
  const lowercase = norm?.lowercase ?? true;
  const stripAccents =
    norm?.strip_accents === undefined || norm?.strip_accents === null
      ? lowercase
      : norm.strip_accents;

  let out = '';
  for (const ch of text) {
    const cp = ch.codePointAt(0) ?? 0;
    if (cleanText) {
      if (cp === 0 || cp === 0xfffd || isControl(ch)) continue;
      if (isWhitespace(ch)) {
        out += ' ';
        continue;
      }
    }
    if (handleChinese && isChineseChar(cp)) {
      out += ` ${ch} `;
    } else {
      out += ch;
    }
  }

  if (lowercase) {
    out = out.toLowerCase();
  }
  if (stripAccents) {
    out = out.normalize('NFD').replace(/[\u0300-\u036f]/g, '');
  }
  return out;
}

function applyMetaspace(
  text: string,
  node: HfPreTokenizerNode | undefined,
): string[] {
  const replacement = node?.replacement ?? '▁';
  const prependScheme = node?.prepend_scheme ?? 'always';
  const shouldSplit = node?.split ?? true;

  let transformed = text.replace(/ /g, replacement);
  if (
    transformed.length > 0 &&
    (prependScheme === 'always' || prependScheme === 'first') &&
    !transformed.startsWith(replacement)
  ) {
    transformed = replacement + transformed;
  }

  if (!shouldSplit || transformed.length === 0) {
    return transformed.length > 0 ? [transformed] : [];
  }

  const parts: string[] = [];
  let start = 0;
  for (let i = 1; i < transformed.length; i++) {
    if (transformed[i] === replacement) {
      parts.push(transformed.slice(start, i));
      start = i;
    }
  }
  parts.push(transformed.slice(start));
  return parts.filter((p) => p.length > 0);
}

export type HfTokenizerKind = 'wordpiece' | 'bpe' | 'unigram';

/**
 * Zero-compile pure-TypeScript Hugging Face `tokenizer.json` engine supporting:
 *  - WordPiece (BERT / Chinese MPU) with BertNormalizer & BertPreTokenizer
 *  - ByteLevel BPE (RoBERTa / English MPU) with GPT-2 byte bijection & merge ranks
 *  - Unigram SentencePiece (DeBERTa-v3 / Desklib) with Metaspace & Viterbi DP
 */
export class HfTokenizer {
  readonly kind: HfTokenizerKind;
  readonly clsId: number;
  readonly sepId: number;
  readonly unkId: number;

  private readonly vocab: Map<string, number>;
  private readonly normalizers: HfNormalizerNode[];
  private readonly preTokenizers: HfPreTokenizerNode[];
  private readonly continuingPrefix: string;
  private readonly maxInputCharsPerWord: number;
  private readonly mergeRanks: Map<string, number>;
  private readonly bpeCache = new Map<string, string[]>();
  private readonly unigramPieces: Map<string, { id: number; score: number }>;
  private readonly unigramMaxLen: number;
  private readonly unigramUnkScore: number;
  private readonly fuseUnk: boolean;

  constructor(parsed: HfTokenizerJson) {
    const model = parsed.model ?? {};
    const rawVocab = model.vocab;
    const isArrayVocab = Array.isArray(rawVocab);

    const declaredType = (model.type ?? '').toLowerCase();
    if (declaredType === 'unigram' || (!declaredType && isArrayVocab)) {
      this.kind = 'unigram';
    } else if (
      declaredType === 'bpe' ||
      (!declaredType && Array.isArray(model.merges) && model.merges.length > 0)
    ) {
      this.kind = 'bpe';
    } else {
      this.kind = 'wordpiece';
    }

    this.vocab = new Map<string, number>();
    this.unigramPieces = new Map<string, { id: number; score: number }>();
    let minScore = 0;
    let maxPieceLen = 1;

    if (Array.isArray(rawVocab)) {
      for (let i = 0; i < rawVocab.length; i++) {
        const entry = rawVocab[i];
        if (!Array.isArray(entry) || typeof entry[0] !== 'string') continue;
        const piece = entry[0];
        const score = typeof entry[1] === 'number' ? entry[1] : 0;
        this.vocab.set(piece, i);
        this.unigramPieces.set(piece, { id: i, score });
        if (score < minScore) minScore = score;
        const charLen = Array.from(piece).length;
        if (charLen > maxPieceLen) maxPieceLen = charLen;
      }
    } else if (rawVocab && typeof rawVocab === 'object') {
      for (const [tok, id] of Object.entries(rawVocab)) {
        if (typeof id === 'number') {
          this.vocab.set(tok, id);
        }
      }
    }

    if (Array.isArray(parsed.added_tokens)) {
      for (const t of parsed.added_tokens) {
        if (typeof t.content === 'string' && typeof t.id === 'number') {
          this.vocab.set(t.content, t.id);
        }
      }
    }

    this.unigramMaxLen = maxPieceLen;
    this.unigramUnkScore = minScore - 10.0;
    this.fuseUnk = Boolean(model.fuse_unk ?? true);
    this.continuingPrefix = model.continuing_subword_prefix ?? '##';
    this.maxInputCharsPerWord = model.max_input_chars_per_word ?? 100;

    this.mergeRanks = new Map<string, number>();
    if (Array.isArray(model.merges)) {
      for (let i = 0; i < model.merges.length; i++) {
        const m = model.merges[i];
        if (typeof m === 'string') {
          this.mergeRanks.set(m, i);
        } else if (Array.isArray(m) && m.length === 2) {
          this.mergeRanks.set(`${m[0]} ${m[1]}`, i);
        }
      }
    }

    this.normalizers = flattenNormalizers(parsed.normalizer);
    this.preTokenizers = flattenPreTokenizers(parsed.pre_tokenizer);

    const specials = extractSpecialTokens(parsed, this.vocab);
    this.clsId = specials.clsId;
    this.sepId = specials.sepId;
    this.unkId = specials.unkId;
  }

  private encodeWordPiece(text: string): number[] {
    const bertNorm = this.normalizers.find((n) => n.type === 'BertNormalizer');
    const normalized = runBertNormalizer(text, bertNorm);
    const words = normalized
      .split(/\s+/u)
      .filter((w) => w.length > 0)
      .flatMap(splitBertWord);

    const ids: number[] = [];
    for (const token of words) {
      const chars = Array.from(token);
      if (chars.length > this.maxInputCharsPerWord) {
        ids.push(this.unkId);
        continue;
      }

      let isBad = false;
      let start = 0;
      const subTokens: number[] = [];

      while (start < chars.length) {
        let end = chars.length;
        let curId: number | undefined;
        while (start < end) {
          let substr = chars.slice(start, end).join('');
          if (start > 0) substr = this.continuingPrefix + substr;
          const id = this.vocab.get(substr);
          if (id !== undefined) {
            curId = id;
            break;
          }
          end--;
        }
        if (curId === undefined) {
          isBad = true;
          break;
        }
        subTokens.push(curId);
        start = end;
      }

      if (isBad) {
        ids.push(this.unkId);
      } else {
        ids.push(...subTokens);
      }
    }
    return ids;
  }

  private runBpeMerges(token: string): string[] {
    const cached = this.bpeCache.get(token);
    if (cached) return cached;

    let word = Array.from(token);
    if (word.length <= 1) return word;

    while (word.length > 1) {
      let bestRank = Infinity;
      let bestPairA = '';
      let bestPairB = '';

      for (let i = 0; i < word.length - 1; i++) {
        const rank = this.mergeRanks.get(`${word[i]} ${word[i + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestPairA = word[i];
          bestPairB = word[i + 1];
        }
      }

      if (bestRank === Infinity) break;

      const merged: string[] = [];
      let i = 0;
      while (i < word.length) {
        if (i < word.length - 1 && word[i] === bestPairA && word[i + 1] === bestPairB) {
          merged.push(bestPairA + bestPairB);
          i += 2;
        } else {
          merged.push(word[i]);
          i += 1;
        }
      }
      word = merged;
    }

    if (this.bpeCache.size < 4096) {
      this.bpeCache.set(token, word);
    }
    return word;
  }

  private encodeBpe(text: string): number[] {
    const byteLevel = this.preTokenizers.find((p) => p.type === 'ByteLevel');
    const addPrefixSpace = Boolean(byteLevel?.add_prefix_space);
    let input = text;
    if (addPrefixSpace && input.length > 0 && !input.startsWith(' ')) {
      input = ` ${input}`;
    }

    const matches = input.match(GPT2_PRETOKENIZE_RE) ?? [];
    const ids: number[] = [];

    for (const chunk of matches) {
      const bytes = UTF8_ENCODER.encode(chunk);
      let byteStr = '';
      for (let i = 0; i < bytes.length; i++) {
        byteStr += BYTE_TO_UNICODE[bytes[i]];
      }
      const pieces = this.runBpeMerges(byteStr);
      for (const piece of pieces) {
        ids.push(this.vocab.get(piece) ?? this.unkId);
      }
    }
    return ids;
  }

  private normalizeUnigram(text: string): string {
    let out = text;
    const stripNode = this.normalizers.find((n) => n.type === 'Strip');
    if (stripNode) {
      if (stripNode.strip_left && stripNode.strip_right) out = out.trim();
      else if (stripNode.strip_left) out = out.trimStart();
      else if (stripNode.strip_right) out = out.trimEnd();
    }

    // NFKC matches the bulk of SentencePiece's precompiled charsmap normalization
    out = out.normalize('NFKC');

    for (const node of this.normalizers) {
      if (node.type === 'Replace' && node.pattern) {
        const replacement = node.content ?? '';
        if (node.pattern.Regex) {
          out = out.replace(new RegExp(node.pattern.Regex, 'g'), replacement);
        } else if (node.pattern.String) {
          out = out.split(node.pattern.String).join(replacement);
        }
      }
    }
    return out;
  }

  private encodeUnigramChunk(chunk: string): number[] {
    const chars = Array.from(chunk);
    const n = chars.length;
    if (n === 0) return [];

    // Viterbi DP maximizing cumulative log probability
    const bestScore = new Float64Array(n + 1);
    bestScore.fill(-Infinity);
    bestScore[0] = 0;
    const prevIdx = new Int32Array(n + 1);
    const chosenId = new Int32Array(n + 1);

    for (let i = 0; i < n; i++) {
      if (bestScore[i] === -Infinity) continue;
      let hasSingleCharMatch = false;
      const limit = Math.min(n, i + this.unigramMaxLen);

      let candidate = '';
      for (let j = i; j < limit; j++) {
        candidate += chars[j];
        const piece = this.unigramPieces.get(candidate);
        if (piece !== undefined) {
          if (j === i) hasSingleCharMatch = true;
          const score = bestScore[i] + piece.score;
          if (score > bestScore[j + 1]) {
            bestScore[j + 1] = score;
            prevIdx[j + 1] = i;
            chosenId[j + 1] = piece.id;
          }
        }
      }

      if (!hasSingleCharMatch) {
        const score = bestScore[i] + this.unigramUnkScore;
        if (score > bestScore[i + 1]) {
          bestScore[i + 1] = score;
          prevIdx[i + 1] = i;
          chosenId[i + 1] = this.unkId;
        }
      }
    }

    const revIds: number[] = [];
    let pos = n;
    while (pos > 0) {
      revIds.push(chosenId[pos]);
      pos = prevIdx[pos];
    }
    revIds.reverse();

    if (!this.fuseUnk) return revIds;

    const fused: number[] = [];
    for (const id of revIds) {
      if (id === this.unkId && fused.length > 0 && fused[fused.length - 1] === this.unkId) {
        continue;
      }
      fused.push(id);
    }
    return fused;
  }

  private encodeUnigram(text: string): number[] {
    const normalized = this.normalizeUnigram(text);
    const metaspace = this.preTokenizers.find((p) => p.type === 'Metaspace');
    const chunks = applyMetaspace(normalized, metaspace);
    const ids: number[] = [];
    for (const chunk of chunks) {
      ids.push(...this.encodeUnigramChunk(chunk));
    }
    return ids;
  }

  encode(text: string, maxLength = 512): EncodedSequence {
    let contentIds: number[];
    if (this.kind === 'bpe') {
      contentIds = this.encodeBpe(text);
    } else if (this.kind === 'unigram') {
      contentIds = this.encodeUnigram(text);
    } else {
      contentIds = this.encodeWordPiece(text);
    }

    // Reserve 2 slots for [CLS]/<s> and trailing [SEP]/</s> (critical for Desklib 768-token window)
    const maxContent = Math.max(1, maxLength - 2);
    const truncated = contentIds.length > maxContent;
    if (truncated) {
      contentIds = contentIds.slice(0, maxContent);
    }

    const inputIds = [this.clsId, ...contentIds, this.sepId];
    const attentionMask = new Array<number>(inputIds.length).fill(1);

    return { inputIds, attentionMask, truncated };
  }
}

export function clearHfTokenizerCache(): void {
  tokenizerCache.clear();
}

/**
 * Loads and caches a Hugging Face `tokenizer.json` file.
 * Cache key includes mtime & size so replaced files reload automatically.
 */
export async function loadHfTokenizer(
  tokenizerPath: string,
): Promise<HfTokenizer | null> {
  if (!existsSync(tokenizerPath)) return null;
  try {
    const st = await stat(tokenizerPath);
    const cacheKey = `${tokenizerPath}:${st.mtimeMs}:${st.size}`;
    const hit = tokenizerCache.get(cacheKey);
    if (hit) {
      tokenizerCache.delete(cacheKey);
      tokenizerCache.set(cacheKey, hit);
      return hit;
    }

    const raw = await readFile(tokenizerPath, 'utf8');
    const parsed = JSON.parse(raw) as HfTokenizerJson;
    if (!parsed.model?.vocab) return null;

    const tokenizer = new HfTokenizer(parsed);
    if (tokenizerCache.size >= MAX_CACHE_SIZE) {
      const oldest = tokenizerCache.keys().next().value;
      if (oldest) tokenizerCache.delete(oldest);
    }
    tokenizerCache.set(cacheKey, tokenizer);
    return tokenizer;
  } catch {
    return null;
  }
}

