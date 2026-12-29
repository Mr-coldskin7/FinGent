/**
 * 把各种底层错误（浏览器 fetch 失败、JSON 解析失败、超时）统一翻译成可直接展示给用户的中文提示。
 * 原始报错（如 "Failed to fetch"、"NetworkError"）只会让用户困惑，不直接展示。
 */
import { tr, tx } from './i18n';
const NETWORK_RE = /failed to fetch|networkerror|network error|load failed|fetch failed|network request failed/i;

/** FastAPI answers unknown paths with exactly this: the running backend predates the feature. */
export function httpError(status: number, detail?: unknown): Error {
  if (status === 404 && (detail === 'Not Found' || detail === undefined)) {
    return new Error(tx('正在运行的后端是旧版本，没有这个功能。请重启后端（8000 端口）后再试。'));
  }
  return new Error(typeof detail === 'string' && detail ? detail : tx('请求失败（HTTP {0}）', status));
}

export function friendlyError(e: unknown, fallback = tx('请求失败，请稍后重试')): string {
  const raw = e instanceof Error ? e.message : typeof e === 'string' ? e : '';
  if (NETWORK_RE.test(raw)) {
    return tx('后端服务暂时无响应，请稍后重试。若持续出现，请确认后端服务已启动（8000 端口）。');
  }
  if (e instanceof SyntaxError) {
    return tx('服务返回了异常数据，请稍后重试。');
  }
  if (/timeout|超时|aborted/i.test(raw)) {
    return tx('请求超时，请稍后重试。');
  }
  return tr(raw) || fallback;
}
