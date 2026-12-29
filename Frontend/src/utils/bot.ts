/** 小机器人头像：一个纯色形状加两颗胶囊眼睛，存成 `bot:形状-神态`。 */
export interface BotLook {
  shape: number;
  gaze: number;
}

/** 都画在 64×64 里；eyes 是两眼中点，避免眼睛落在尖角上。 */
export const SHAPES: { name: string; path: string; eyes: [number, number] }[] = [
  { name: '圆球', path: 'M32 5a27 27 0 1 1 0 54a27 27 0 1 1 0-54z', eyes: [32, 30] },
  { name: '方糖', path: 'M20 7h24a13 13 0 0 1 13 13v24a13 13 0 0 1-13 13H20A13 13 0 0 1 7 44V20A13 13 0 0 1 20 7z', eyes: [32, 30] },
  { name: '胶囊', path: 'M22 13h20a19 19 0 0 1 0 38H22a19 19 0 0 1 0-38z', eyes: [32, 31] },
  { name: '小猫', path: 'M9 13c0-6 5-8 9-4l6 5c5-1.300 11-1.300 16 0l6-5c4-4 9-2 9 4v21c0 15-10 24-23 24S9 49 9 34z', eyes: [32, 34] },
  { name: '幽灵', path: 'M32 5c14 0 23 10 23 24v24c0 6-5 7-8 3s-6-4-8 0-5 4-7 0-5-4-7 0-5 4-8 0-8 3-8-3V29C9 15 18 5 32 5z', eyes: [32, 28] },
  { name: '云朵', path: 'M17 52C4 52 1 36 12 31 9 18 23 11 31 17c9-9 24-2 22 11 11 5 9 24-5 24z', eyes: [32, 36] },
  { name: '水滴', path: 'M28 7c2-3 6-3 8 0 8 11 19 19 19 31a23 21 0 0 1-46 0C9 26 20 18 28 7z', eyes: [32, 36] },
  { name: '小熊', path: 'M10 24C1 17 10 3 21 10c7-3 15-3 22 0 11-7 20 7 11 14 9 19-3 35-22 35S1 43 10 24z', eyes: [32, 34] },
  { name: '花朵', path: 'M32 14c3-12 21-8 17 5 12-3 16 14 4 17 7 10-8 20-15 11-3 13-20 11-19-2-12 4-19-12-7-17C2 19 14 7 23 14c3-4 6-4 9 0z', eyes: [32, 31] },
  { name: '山丘', path: 'M25 12c4-7 10-7 14 0l18 30c5 8 1 15-8 15H15c-9 0-13-7-8-15z', eyes: [32, 39] },
  { name: '宝石', path: 'M27 6.500c3-2 7-2 10 0l15 9c3 2 5 5 5 8v17c0 3-2 6-5 8l-15 9c-3 2-7 2-10 0l-15-9c-3-2-5-5-5-8v-17c0-3 2-6 5-8z', eyes: [32, 31] },
  { name: '豆豆', path: 'M20 8c12-6 27-1 33 11 7 15 4 33-11 38-10 3-16-4-24-8C3 41 3 17 20 8z', eyes: [32, 30] },
];

/** 神态：两眼的偏移和头的倾斜角度 */
export const GAZES = [
  { x: 0, y: 0, tilt: 0 },
  { x: 5, y: -2, tilt: 8 },
  { x: -5, y: -2, tilt: -8 },
  { x: 3, y: 3, tilt: -5 },
];

const BUILT_IN: Record<string, string> = {
  'technical-nerd': 'bot:1-1',
  morefit: 'bot:7-0',
  'risk-manager': 'bot:10-0',
  'sentiment-analyzer': 'bot:5-2',
  'anomaly-attribution': 'bot:3-1',
  'macro-analyst': 'bot:0-2',
  'stock-screener': 'bot:6-3',
  'tiktok-auntie': 'bot:8-1',
};

export function parseBot(value: string): BotLook | null {
  const m = /^bot:(\d{1,2})-(\d)$/.exec(value);
  if (!m) return null;
  const look = { shape: +m[1]!, gaze: +m[2]! };
  return look.shape < SHAPES.length && look.gaze < GAZES.length ? look : null;
}

export const botValue = (look: BotLook): string => `bot:${look.shape}-${look.gaze}`;

/** 没有设置头像时，按名字固定生成一个，每次看到的都一样。 */
export function defaultBot(name: string): string {
  if (BUILT_IN[name]) return BUILT_IN[name];
  let h = 7;
  for (const c of name) h = (h * 31 + c.codePointAt(0)!) % 1_000_003;
  return botValue({ shape: h % SHAPES.length, gaze: Math.floor(h / SHAPES.length) % GAZES.length });
}

/** 深色身体配白眼睛，浅色身体配黑眼睛。 */
export function eyeColor(hex: string): string {
  const n = parseInt(hex.slice(1), 16);
  const light = 0.299 * (n >> 16) + 0.587 * ((n >> 8) & 255) + 0.114 * (n & 255);
  return light > 125 ? '#17181c' : '#ffffff';
}
