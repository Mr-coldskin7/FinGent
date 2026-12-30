/** 当前登录的账号。会话令牌存在这个浏览器里，每次请求由 apiFetch 带上。 */
import { ref } from 'vue';
import { SESSION_KEY, sessionLost } from './api';
import { call } from './studio';

export interface User { id: string; username: string }

/** null = 还没登录；后端关闭了账号功能时是一个没有名字的本机用户 */
export const user = ref<User | null>(null);

/** 有账号之前浏览器自己生成的编号，注册时用它把旧对话带过来 */
const LEGACY_KEY = 'fingent_user_id';

function legacyId(): string {
  const id = localStorage.getItem(LEGACY_KEY) || `user_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  localStorage.setItem(LEGACY_KEY, id);
  return id;
}

export async function whoAmI(): Promise<void> {
  const me = await call<{ required: boolean; user: User | null }>('/auth/me');
  user.value = me.user ?? (me.required ? null : { id: legacyId(), username: '' });
}

export async function signIn(mode: 'login' | 'register', username: string, password: string): Promise<void> {
  const previous = mode === 'register' ? { previous_user_id: localStorage.getItem(LEGACY_KEY) ?? '' } : {};
  const got = await call<{ token: string; user: User }>(`/auth/${mode}`, 'POST', { username, password, ...previous });
  localStorage.setItem(SESSION_KEY, got.token);
  if (mode === 'register') localStorage.removeItem(LEGACY_KEY);
  user.value = got.user;
}

export async function signOut(): Promise<void> {
  await call('/auth/logout', 'POST').catch(() => {});
  localStorage.removeItem(SESSION_KEY);
  // A full reload drops everything the previous person had on screen or in memory.
  location.reload();
}

/** 会话过期：回到登录页 */
sessionLost.handler = () => {
  if (!user.value) return;
  localStorage.removeItem(SESSION_KEY);
  location.reload();
};
