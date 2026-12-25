export type L2PromptPreset =
  | 'general'
  | 'ecommerce_refund'
  | 'document_tampering';

export interface L2PromptTemplate {
  id: L2PromptPreset;
  name: string;
  description: string;
  systemPrompt: string;
  userPrompt: string;
}

const JSON_OUTPUT_CONTRACT =
  'Return ONLY a strict JSON object with keys: ' +
  '"ai_probability" (number 0.0-1.0 for overall synthetic/tampered probability), ' +
  '"local_tampering_score" (number 0.0-1.0 specifically for localized inpainting/splicing/photoshopping; 0.0 if none), ' +
  '"domain_tag" (one of "authentic", "full_synthetic", "local_inpainting", "photoshop_splice", "deepfake_face"), ' +
  '"reasoning" (concise Chinese forensic report pointing to specific anomalies or authentic photographic cues), ' +
  '"signals" (array of short anomaly labels), and ' +
  '"bounding_boxes" (optional array of normalized { "x": 0..1, "y": 0..1, "width": 0..1, "height": 0..1, "label": string, "score": 0..1 } for suspicious regions).';

/**
 * Structured MLLM forensic prompt templates grounded in:
 * - Jia et al., CVPRW 2024 ("Can ChatGPT Detect DeepFakes?")
 * - Xu et al., ICLR 2025 ("FakeShield": Domain Tag-guided Explainable Forgery Detection)
 * - Locate-Then-Examine (CVPR 2026): grounded region reasoning before final verdict
 */
export const L2_IMAGE_PROMPT_TEMPLATES: Record<
  L2PromptPreset,
  L2PromptTemplate
> = {
  general: {
    id: 'general',
    name: '通用多模态图像取证（Locate-Then-Examine）',
    description:
      '先定位可疑区域再综合研判几何结构、光影物理一致性、背景文字与表面微纹理异常',
    systemPrompt: `You are a digital media forensics analyst following a Locate-Then-Examine workflow. First locate any suspicious regions, then inspect: (1) anatomical/structural geometry (hands, eyes, teeth, reflections, straight lines), (2) lighting and shadow physics consistency, (3) background text/signage coherence, and (4) unnatural surface micro-textures or local splicing boundaries. ${JSON_OUTPUT_CONTRACT}`,
    userPrompt:
      '请先定位可疑区域，再结合以下前置 L0/L1 取证线索对图片进行多模态取证分析，严格输出 JSON。',
  },
  ecommerce_refund: {
    id: 'ecommerce_refund',
    name: '电商“仅退款”AI 假图风控',
    description:
      '专用于识别商品破损、发霉、污渍、烧焦等 AI 局部重绘（Inpainting）伪造售后图',
    systemPrompt: `You are an e-commerce anti-fraud forensics specialist. Inspect this customer after-sales photo specifically for AI-inpainted or AI-generated fake product damage (such as synthetic cracks, mold, stains, burns, or broken packaging). Distinguish full-image synthesis from localized inpainting on a real product photo. Check: (1) whether the damage boundary blends unnaturally with surrounding product texture/lighting, (2) inconsistent noise grain or blur between damaged area and untouched regions, (3) physically impossible fracture/stain geometry, and (4) distorted brand logos or packaging text near the defect. ${JSON_OUTPUT_CONTRACT}`,
    userPrompt:
      '这是一张电商售后理赔图。请重点排查商品破损/污渍/发霉区域是否存在 AI 局部重绘（Inpainting）或 PS 拼接痕迹，标注可疑区域坐标并严格输出 JSON。',
  },
  document_tampering: {
    id: 'document_tampering',
    name: '证件 / 票据 / 合同文字篡改取证',
    description:
      '专用于识别身份证、发票、体检单、合同金额与公章区域的局部涂改或 AI 生成伪造',
    systemPrompt: `You are a forensic document examiner. Inspect this ID card, receipt, invoice, or contract image for localized text/number tampering, seal/stamp splicing, or full AI generation. Check: (1) font kerning, baseline alignment, stroke sharpness, and color temperature differences on key digits/names/dates, (2) background paper texture or security guilloche pattern discontinuities around text fields, (3) unnatural compression block halos around edited numbers, and (4) inconsistent perspective or lighting on stamps/signatures. ${JSON_OUTPUT_CONTRACT}`,
    userPrompt:
      '这是一张证件/票据/文档图片。请重点排查关键数字、姓名、日期与印章区域是否存在局部篡改或 AI 伪造，标注异常区域坐标并严格输出 JSON。',
  },
};
