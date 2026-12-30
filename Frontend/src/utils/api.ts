/**
 * 后端请求封装：统一 API 地址，并自动附带访问令牌（Authorization: Bearer）。
 *
 * 令牌保存在 localStorage（仅本机浏览器）。后端未配置 FINGENT_API_TOKEN 时可留空，
 * 此时仅本机回环地址可访问受保护接口；远程访问必须配置令牌。
 * 鉴权规则见后端 api_auth.py 与 docs/AUTH.md。
 */

import { lang } from './i18n';

export const API_BASE: string = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

const TOKEN_KEY = 'fingent.apiToken';
export const SESSION_KEY = 'fingent.session';
/** account.ts 在这里登记：会话失效时回到登录页 */
export const sessionLost: { handler?: () => void } = {};

export function getApiToken(): string {
  try {
    return localStorage.getItem(TOKEN_KEY) || '';
  } catch {
    return '';
  }
}

export function setApiToken(token: string): void {
  const value = token.trim();
  try {
    if (value) {
      localStorage.setItem(TOKEN_KEY, value);
    } else {
      localStorage.removeItem(TOKEN_KEY);
    }
  } catch {
    // 隐私模式 / 禁用存储时写入会抛异常；令牌只是存不住，不应让设置页崩溃
  }
}

/** 与 fetch 等价的调用；自动加上 Authorization 头（调用方已显式设置时不覆盖）。 */
export async function apiFetch(input: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers || {});
  headers.set('Accept-Language', lang.value); // 角色用这种语言回答
  const token = getApiToken();
  if (token && !headers.has('Authorization')) {
    headers.set('Authorization', `Bearer ${token}`);
  }
  let session = '';
  try {
    session = localStorage.getItem(SESSION_KEY) || '';
  } catch {
    // 存储不可用时按未登录处理
  }
  if (session) headers.set('X-FinGent-Session', session);
  const res = await fetch(input, { ...init, headers });
  if (res.status === 401 && sessionLost.handler) {
    const body = await res.clone().json().catch(() => null);
    if (body?.code === 'login_required') sessionLost.handler();
  }
  return res;
}
