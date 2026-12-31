/** 推送渠道有没有连上，以及从别的页面带人去连接。 */
import { ref } from 'vue';
import { call } from './studio';

export const CHANNELS: Record<string, string> = { feishu: '飞书', wecom: '企业微信', email: '邮箱', ilink: '微信' };
/** null = 还没查过，或者没查到 */
export const connected = ref<string[] | null>(null);
/** App 看到后打开设置里的推送一栏 */
export const askPush = ref(false);

interface Status { channels: Record<string, boolean>; ilink?: { owner_count: number } }
export async function loadChannels() {
  try {
    const s = await call<Status>('/push/status');
    connected.value = Object.keys(CHANNELS).filter((c) => (c === 'ilink' ? !!s.ilink?.owner_count : s.channels[c]));
  } catch {
    connected.value = null;
  }
}
