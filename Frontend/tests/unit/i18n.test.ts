import fs from 'node:fs';
import path from 'node:path';
import { parse } from '@vue/compiler-sfc';
import { afterEach, describe, expect, it } from 'vitest';
import { EN } from '../../src/utils/en';
import { FIELD_TEXT, GROUPS } from '../../src/utils/envFields';
import { lang, tr, tx } from '../../src/utils/i18n';

const HAN = /[一-鿿]/;
const SRC = path.resolve(__dirname, '../../src');
const files = (fs.readdirSync(SRC, { recursive: true }) as string[]).filter(
  (f) => /\.(vue|ts)$/.test(f) && !/^(replay|types)\b|utils\/en(Patterns|Fields)?\.ts$|envFields/.test(f),
);

afterEach(() => {
  lang.value = 'zh';
});

describe('中英文', () => {
  it('每一句 tx() 都有英文', () => {
    const missing = files.flatMap((f) => {
      const code = fs.readFileSync(path.join(SRC, f), 'utf8');
      return [...code.matchAll(/tx\('((?:[^'\\]|\\.)*)'/g)]
        .map((m) => m[1]!.replace(/\\n/g, '\n').replace(/\\'/g, "'"))
        .filter((k) => HAN.test(k) && !(k in EN))
        .map((k) => `${f}: ${k}`);
    });
    expect(missing).toEqual([]);
  });

  it('模板里没有绕过 tx() 的中文', () => {
    const bare = files.filter((f) => f.endsWith('.vue')).flatMap((f) => {
      const html = parse(fs.readFileSync(path.join(SRC, f), 'utf8')).descriptor.template?.content ?? '';
      const rest = html.replace(/<!--[\s\S]*?-->/g, '').replace(/'(?:[^'\\]|\\.)*'/g, '');
      return rest.split('\n').filter((l) => HAN.test(l)).map((l) => `${f}: ${l.trim()}`);
    });
    expect(bare).toEqual([]);
  });

  it('占位符中英文一致', () => {
    const slots = (s: string) => [...new Set(s.match(/\{\d\}/g) ?? [])].sort().join();
    expect(Object.entries(EN).filter(([k, v]) => slots(v).split(',').some((x) => x && !slots(k).includes(x)))).toEqual([]);
  });

  it('设置页的每一项都有英文', () => {
    const all = [...Object.values(GROUPS).flatMap((g) => [g.title, g.about]), ...Object.values(FIELD_TEXT).flat()];
    expect(all.filter((s) => s && HAN.test(s) && !(s in EN))).toEqual([]);
  });

  it('翻译后端拼出的句子，认不出的保留原文', () => {
    expect(tx('共 {0} 步', 3)).toBe('共 3 步');
    expect(tr('API_PORT：必须在 1 到 65535 之间')).toContain('必须');
    lang.value = 'en';
    expect(tr('API_PORT：必须在 1 到 65535 之间')).toBe('API_PORT: must be between 1 and 65535');
    expect(tr('高风险：NVDA 触发异动预警：放量，波及 2 个直接持仓组合')).toBe('High risk: NVDA unusual move: High volume, affects 2 portfolios directly');
    expect(tr('模型自己写的中文')).toBe('模型自己写的中文');
  });
});
