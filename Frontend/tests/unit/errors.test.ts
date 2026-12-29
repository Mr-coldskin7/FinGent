import { describe, expect, it } from 'vitest';
import { friendlyError } from '../../src/utils/errors';

describe('friendlyError', () => {
  it.each(['Failed to fetch', 'NetworkError when attempting to fetch resource.', 'Load failed', 'fetch failed'])(
    '网络错误 "%s" 翻译成后端无响应提示',
    (msg) => {
      expect(friendlyError(new TypeError(msg))).toContain('后端服务暂时无响应');
    },
  );

  it('JSON 解析失败 → 异常数据提示', () => {
    expect(friendlyError(new SyntaxError('Unexpected token < in JSON'))).toBe('服务返回了异常数据，请稍后重试。');
  });

  it('超时 / 中止 → 超时提示', () => {
    expect(friendlyError(new Error('The operation was aborted'))).toBe('请求超时，请稍后重试。');
    expect(friendlyError('请求超时')).toBe('请求超时，请稍后重试。');
  });

  it('其它错误保留原文；没有信息时用 fallback', () => {
    expect(friendlyError(new Error('HTTP 500'))).toBe('HTTP 500');
    expect(friendlyError({})).toBe('请求失败，请稍后重试');
    expect(friendlyError(null, '自定义')).toBe('自定义');
  });
});
