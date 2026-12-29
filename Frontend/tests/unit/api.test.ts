import { afterEach, describe, expect, it, vi } from 'vitest';
import { apiFetch, getApiToken, setApiToken } from '../../src/utils/api';

afterEach(() => localStorage.clear());

describe('访问令牌', () => {
  it('保存时去掉首尾空白，空串等于清除', () => {
    setApiToken('  abc  ');
    expect(getApiToken()).toBe('abc');
    setApiToken('   ');
    expect(getApiToken()).toBe('');
  });
});

describe('apiFetch', () => {
  it('有令牌时附带 Bearer 头', async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response('{}'));
    vi.stubGlobal('fetch', fetchMock);
    setApiToken('tok');
    await apiFetch('http://x/api', { method: 'POST' });
    const [, init] = fetchMock.mock.calls[0]!;
    expect(new Headers(init.headers).get('Authorization')).toBe('Bearer tok');
    expect(init.method).toBe('POST');
  });

  it('没有令牌时不加头；调用方显式设置的 Authorization 不被覆盖', async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response('{}'));
    vi.stubGlobal('fetch', fetchMock);
    await apiFetch('http://x/a');
    expect(new Headers(fetchMock.mock.calls[0]![1].headers).has('Authorization')).toBe(false);

    setApiToken('tok');
    await apiFetch('http://x/b', { headers: { Authorization: 'Basic zzz' } });
    expect(new Headers(fetchMock.mock.calls[1]![1].headers).get('Authorization')).toBe('Basic zzz');
  });
});

describe('存储不可用', () => {
  it('写入抛异常时 setApiToken 不崩溃，getApiToken 返回空串', () => {
    const broken = {
      getItem: () => {
        throw new Error('SecurityError');
      },
      setItem: () => {
        throw new Error('QuotaExceededError');
      },
      removeItem: () => {
        throw new Error('SecurityError');
      },
      clear: () => {},
    };
    vi.stubGlobal('localStorage', broken);
    expect(() => setApiToken('x')).not.toThrow();
    expect(() => setApiToken('')).not.toThrow();
    expect(getApiToken()).toBe('');
  });
});
