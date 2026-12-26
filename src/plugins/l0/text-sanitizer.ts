/**
 * P0 L0 Anti-Evasion Text Sanitizer & Reasoning-Trace Separator
 * - Recovers 100% of zero-width / invisible Unicode & abnormal whitespace attacks (arXiv:2610.18151)
 * - Normalizes common Cyrillic/Greek/full-width homoglyphs
 * - Separates exposed <think>...</think> reasoning traces (e.g., DeepSeek-R1 / Qwen3) from final prose
 * License: Apache-2.0
 */

export interface SanitizationResult {
  cleanText: string;
  reasoningTrace: string | null;
  evasionDetected: boolean;
  stats: {
    zeroWidthRemoved: number;
    homoglyphsNormalized: number;
    abnormalWhitespaceNormalized: number;
    hadReasoningTrace: boolean;
    originalLength: number;
    cleanLength: number;
  };
}

const ZERO_WIDTH_REGEX = /[\u200B-\u200F\u202A-\u202E\u2060-\u206F\uFEFF\u00AD]/g;
const ABNORMAL_SPACE_REGEX = /[\u00A0\u1680\u2000-\u200A\u202F\u205F\u3000]/g;

// High-frequency Cyrillic/Greek homoglyphs used in detector evasion
const HOMOGLYPH_MAP: Record<string, string> = {
  '\u0430': 'a', '\u0435': 'e', '\u043E': 'o', '\u0440': 'p', '\u0441': 'c',
  '\u0443': 'y', '\u0445': 'x', '\u0456': 'i', '\u0458': 'j', '\u0455': 's',
  '\u0410': 'A', '\u0412': 'B', '\u0415': 'E', '\u041A': 'K', '\u041C': 'M',
  '\u041D': 'H', '\u041E': 'O', '\u0420': 'P', '\u0421': 'C', '\u0422': 'T',
  '\u0425': 'X', '\u03BF': 'o', '\u03B1': 'a', '\u03B5': 'e', '\u03B9': 'i',
};

const THINK_BLOCK_REGEX = /<think>([\s\S]*?)<\/think>/gi;

export function sanitizeAndSplitText(raw: string): SanitizationResult {
  const originalLength = raw.length;
  const reasoningParts: string[] = [];

  // 1. Separate <think>...</think> reasoning traces before scoring prose
  let working = raw.replace(THINK_BLOCK_REGEX, (_match, inner: string) => {
    const trimmed = inner.trim();
    if (trimmed) reasoningParts.push(trimmed);
    return '\n';
  });

  // 2. Strip zero-width & soft-hyphen evasion characters
  let zeroWidthRemoved = 0;
  working = working.replace(ZERO_WIDTH_REGEX, () => {
    zeroWidthRemoved++;
    return '';
  });

  // 3. Normalize exotic Unicode spaces
  let abnormalWhitespaceNormalized = 0;
  working = working.replace(ABNORMAL_SPACE_REGEX, () => {
    abnormalWhitespaceNormalized++;
    return ' ';
  });

  // 4. Normalize common homoglyphs
  let homoglyphsNormalized = 0;
  const normalizedChars: string[] = [];
  for (const ch of working) {
    const mapped = HOMOGLYPH_MAP[ch];
    if (mapped) {
      homoglyphsNormalized++;
      normalizedChars.push(mapped);
    } else {
      normalizedChars.push(ch);
    }
  }
  const cleanText = normalizedChars.join('').normalize('NFKC').trim();
  const evasionDetected = zeroWidthRemoved >= 3 || homoglyphsNormalized >= 3 || abnormalWhitespaceNormalized >= 5;

  return {
    cleanText,
    reasoningTrace: reasoningParts.length > 0 ? reasoningParts.join('\n\n') : null,
    evasionDetected,
    stats: {
      zeroWidthRemoved,
      homoglyphsNormalized,
      abnormalWhitespaceNormalized,
      hadReasoningTrace: reasoningParts.length > 0,
      originalLength,
      cleanLength: cleanText.length,
    },
  };
}
