import { extname } from 'node:path';
import { inflateRawSync, inflateSync } from 'node:zlib';

export type DocumentFormat = 'txt' | 'markdown' | 'code' | 'docx' | 'pdf';

export interface ExtractedDocument {
  text: string;
  format: DocumentFormat;
  paragraphs: string[];
  warnings: string[];
}

const CODE_EXTENSIONS = new Set([
  '.ts',
  '.tsx',
  '.js',
  '.jsx',
  '.mjs',
  '.cjs',
  '.py',
  '.java',
  '.go',
  '.rs',
  '.c',
  '.cpp',
  '.cc',
  '.h',
  '.hpp',
  '.cs',
  '.php',
  '.rb',
  '.sh',
  '.ps1',
  '.sql',
  '.json',
  '.yaml',
  '.yml',
  '.xml',
  '.html',
  '.htm',
  '.css',
  '.scss',
  '.toml',
  '.ini',
  '.kt',
  '.swift',
  '.scala',
  '.r',
]);

function decodeXmlEntities(str: string): string {
  return str
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'")
    .replace(/&#x([0-9a-fA-F]+);/g, (_, hex) => {
      const cp = parseInt(hex, 16);
      return Number.isFinite(cp) ? String.fromCodePoint(cp) : '';
    })
    .replace(/&#(\d+);/g, (_, dec) => {
      const cp = parseInt(dec, 10);
      return Number.isFinite(cp) ? String.fromCodePoint(cp) : '';
    });
}

function splitParagraphs(text: string): string[] {
  const normalized = text.replace(/\r\n/g, '\n').replace(/\r/g, '\n').trim();
  if (!normalized) return [];
  const byBlank = normalized
    .split(/\n{2,}/)
    .map((p) => p.trim())
    .filter((p) => p.length > 0);
  if (byBlank.length > 1) return byBlank;
  return normalized
    .split(/\n/)
    .map((p) => p.trim())
    .filter((p) => p.length > 0);
}

/**
 * Pure Node.js ZIP entry reader (supports Stored=0 & Deflate=8) for extracting `word/document.xml` from .docx.
 */
function readZipEntry(zipBuf: Buffer, targetEntry: string): Buffer | null {
  // Locate End of Central Directory (EOCD) signature 0x06054b50
  let eocdOffset = -1;
  const searchStart = Math.max(0, zipBuf.length - 65557);
  for (let i = zipBuf.length - 22; i >= searchStart; i--) {
    if (
      zipBuf[i] === 0x50 &&
      zipBuf[i + 1] === 0x4b &&
      zipBuf[i + 2] === 0x05 &&
      zipBuf[i + 3] === 0x06
    ) {
      eocdOffset = i;
      break;
    }
  }
  if (eocdOffset === -1) return null;

  const cdEntries = zipBuf.readUInt16LE(eocdOffset + 10);
  let cdOffset = zipBuf.readUInt32LE(eocdOffset + 16);

  for (let i = 0; i < cdEntries && cdOffset + 46 <= zipBuf.length; i++) {
    if (zipBuf.readUInt32LE(cdOffset) !== 0x02014b50) break;
    const method = zipBuf.readUInt16LE(cdOffset + 10);
    const compSize = zipBuf.readUInt32LE(cdOffset + 20);
    const fileNameLen = zipBuf.readUInt16LE(cdOffset + 28);
    const extraLen = zipBuf.readUInt16LE(cdOffset + 30);
    const commentLen = zipBuf.readUInt16LE(cdOffset + 32);
    const localHeaderOffset = zipBuf.readUInt32LE(cdOffset + 42);
    const entryName = zipBuf
      .subarray(cdOffset + 46, cdOffset + 46 + fileNameLen)
      .toString('utf8');

    if (entryName === targetEntry) {
      if (localHeaderOffset + 30 > zipBuf.length) return null;
      if (zipBuf.readUInt32LE(localHeaderOffset) !== 0x04034b50) return null;
      const localNameLen = zipBuf.readUInt16LE(localHeaderOffset + 26);
      const localExtraLen = zipBuf.readUInt16LE(localHeaderOffset + 28);
      const dataStart = localHeaderOffset + 30 + localNameLen + localExtraLen;
      const raw = zipBuf.subarray(dataStart, dataStart + compSize);
      if (method === 0) return raw;
      if (method === 8) return inflateRawSync(raw);
      return null;
    }

    cdOffset += 46 + fileNameLen + extraLen + commentLen;
  }
  return null;
}

function extractDocxText(buffer: Buffer): { paragraphs: string[]; warnings: string[] } {
  const warnings: string[] = [];
  const xmlBuf = readZipEntry(buffer, 'word/document.xml');
  if (!xmlBuf) {
    return {
      paragraphs: [],
      warnings: ['无法从该 .docx 文件中读取 word/document.xml，请确认文件未损坏且未加密。'],
    };
  }
  const xml = xmlBuf.toString('utf8');
  const paragraphs: string[] = [];
  const pMatches = xml.match(/<w:p(?:\s[^>]*)?>[\s\S]*?<\/w:p>/g) ?? [];
  for (const pXml of pMatches) {
    const withBreaks = pXml.replace(/<w:tab\s*\/>/g, '\t').replace(/<w:br(?:\s[^>]*)?\/>/g, '\n');
    const parts: string[] = [];
    const tRegex = /<w:t(?:\s[^>]*)?>([\s\S]*?)<\/w:t>/g;
    let m: RegExpExecArray | null;
    while ((m = tRegex.exec(withBreaks)) !== null) {
      parts.push(decodeXmlEntities(m[1]));
    }
    const line = parts.join('').replace(/\u00a0/g, ' ').trim();
    if (line.length > 0) paragraphs.push(line);
  }
  if (paragraphs.length === 0) {
    warnings.push('已解析 .docx，但未提取到可见正文段落（可能仅包含图片或扫描件）。');
  }
  return { paragraphs, warnings };
}

function unescapePdfLiteral(raw: string): string {
  let out = '';
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    if (ch === '\\' && i + 1 < raw.length) {
      const next = raw[++i];
      if (next === 'n') out += '\n';
      else if (next === 'r') out += '\r';
      else if (next === 't') out += '\t';
      else if (next === 'b') out += '\b';
      else if (next === 'f') out += '\f';
      else if (next >= '0' && next <= '7') {
        let oct = next;
        for (let k = 0; k < 2 && i + 1 < raw.length; k++) {
          const d = raw[i + 1];
          if (d >= '0' && d <= '7') {
            oct += d;
            i++;
          } else break;
        }
        out += String.fromCharCode(parseInt(oct, 8));
      } else {
        out += next;
      }
    } else {
      out += ch;
    }
  }
  return out;
}

function decodePdfHexString(hexRaw: string): string {
  const clean = hexRaw.replace(/\s+/g, '');
  if (!clean) return '';
  const padded = clean.length % 2 === 1 ? `${clean}0` : clean;
  const buf = Buffer.from(padded, 'hex');
  // UTF-16BE BOM check (common for CJK PDFs)
  if (buf.length >= 2 && buf[0] === 0xfe && buf[1] === 0xff) {
    let str = '';
    for (let i = 2; i + 1 < buf.length; i += 2) {
      str += String.fromCharCode((buf[i] << 8) | buf[i + 1]);
    }
    return str;
  }
  return buf.toString('latin1');
}

function extractTextFromPdfContentStream(content: string): string[] {
  const lines: string[] = [];
  const btRegex = /BT([\s\S]*?)ET/g;
  let block: RegExpExecArray | null;
  while ((block = btRegex.exec(content)) !== null) {
    const body = block[1];
    const chunks: string[] = [];

    // Match Tj and TJ operators
    const opRegex = /(\((?:\\.|[^\\()])*\)|<[0-9A-Fa-f\s]*>)\s*Tj|\[([\s\S]*?)\]\s*TJ/g;
    let op: RegExpExecArray | null;
    while ((op = opRegex.exec(body)) !== null) {
      if (op[1] !== undefined) {
        if (op[1].startsWith('(')) {
          chunks.push(unescapePdfLiteral(op[1].slice(1, -1)));
        } else if (op[1].startsWith('<')) {
          chunks.push(decodePdfHexString(op[1].slice(1, -1)));
        }
      } else if (op[2] !== undefined) {
        const inner = op[2];
        const partRegex = /\((?:\\.|[^\\()])*\)|<[0-9A-Fa-f\s]*>|(-?\d+(?:\.\d+)?)/g;
        let part: RegExpExecArray | null;
        while ((part = partRegex.exec(inner)) !== null) {
          const tok = part[0];
          if (tok.startsWith('(')) chunks.push(unescapePdfLiteral(tok.slice(1, -1)));
          else if (tok.startsWith('<')) chunks.push(decodePdfHexString(tok.slice(1, -1)));
          else if (part[1] !== undefined && Number(part[1]) < -180) chunks.push(' ');
        }
      }
    }

    const joined = chunks
      .join('')
      .replace(/[\x00-\x08\x0b\x0c\x0e-\x1f]/g, '')
      .replace(/[ \t]{2,}/g, ' ')
      .trim();
    if (joined.length > 0) lines.push(joined);
  }
  return lines;
}

function extractPdfText(buffer: Buffer): { paragraphs: string[]; warnings: string[] } {
  const warnings: string[] = [];
  const latin = buffer.toString('latin1');
  const streamChunks: string[] = [];

  let cursor = 0;
  while (cursor < latin.length) {
    const sIdx = latin.indexOf('stream', cursor);
    if (sIdx === -1) break;
    const dictStart = Math.max(0, sIdx - 512);
    const header = latin.slice(dictStart, sIdx);
    let dataStart = sIdx + 6;
    if (latin[dataStart] === '\r' && latin[dataStart + 1] === '\n') dataStart += 2;
    else if (latin[dataStart] === '\n' || latin[dataStart] === '\r') dataStart += 1;
    else {
      cursor = sIdx + 6;
      continue;
    }

    const eIdx = latin.indexOf('endstream', dataStart);
    if (eIdx === -1) break;
    let dataEnd = eIdx;
    while (dataEnd > dataStart && (latin[dataEnd - 1] === '\n' || latin[dataEnd - 1] === '\r')) {
      dataEnd--;
    }

    const rawBytes = buffer.subarray(dataStart, dataEnd);
    let decodedText: string | null = null;
    if (/\/FlateDecode/.test(header)) {
      try {
        decodedText = inflateSync(rawBytes).toString('latin1');
      } catch {
        try {
          decodedText = inflateRawSync(rawBytes).toString('latin1');
        } catch {
          decodedText = null;
        }
      }
    } else if (!/\/DCTDecode|\/JPXDecode|\/CCITTFaxDecode/.test(header)) {
      decodedText = rawBytes.toString('latin1');
    }

    if (decodedText && decodedText.includes('BT') && decodedText.includes('ET')) {
      streamChunks.push(...extractTextFromPdfContentStream(decodedText));
    }
    cursor = eIdx + 9;
  }

  // Filter out obviously unreadable font-CID garbage lines while keeping valid prose
  const paragraphs = streamChunks
    .map((line) => line.replace(/\s+/g, ' ').trim())
    .filter((line) => line.length >= 2);

  if (paragraphs.length === 0) {
    warnings.push(
      '未从该 PDF 中提取到可选中文本（可能是扫描图片版 PDF、使用了自定义 CID 子集字体或已加密）；建议先 OCR 或粘贴正文进行检测。',
    );
  }
  return { paragraphs, warnings };
}

/**
 * Zero-dependency document text extractor supporting `.txt`, `.md`, source code, `.docx`, and `.pdf`.
 */
export function extractDocumentText(
  buffer: Buffer,
  fileName: string,
  mimeType?: string,
): ExtractedDocument {
  const ext = extname(fileName).toLowerCase();
  const mime = (mimeType ?? '').toLowerCase();

  if (
    ext === '.docx' ||
    mime.includes('wordprocessingml.document')
  ) {
    const { paragraphs, warnings } = extractDocxText(buffer);
    return {
      text: paragraphs.join('\n\n'),
      format: 'docx',
      paragraphs,
      warnings,
    };
  }

  if (ext === '.pdf' || mime === 'application/pdf') {
    const { paragraphs, warnings } = extractPdfText(buffer);
    return {
      text: paragraphs.join('\n\n'),
      format: 'pdf',
      paragraphs,
      warnings,
    };
  }

  if (ext === '.md' || ext === '.markdown') {
    const text = buffer.toString('utf8');
    return {
      text,
      format: 'markdown',
      paragraphs: splitParagraphs(text),
      warnings: [],
    };
  }

  if (CODE_EXTENSIONS.has(ext)) {
    const text = buffer.toString('utf8');
    return {
      text,
      format: 'code',
      paragraphs: text.replace(/\r\n/g, '\n').split('\n'),
      warnings: [],
    };
  }

  const text = buffer.toString('utf8');
  return {
    text,
    format: 'txt',
    paragraphs: splitParagraphs(text),
    warnings: [],
  };
}

