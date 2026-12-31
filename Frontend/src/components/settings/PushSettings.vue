<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue';
import { friendlyError } from '../../utils/errors';
import { tx } from '../../utils/i18n';
import { call } from '../../utils/studio';

interface Status {
  channels: { feishu: boolean; wecom: boolean; email?: boolean; ilink: boolean };
  ilink: {
    bridge_ready: boolean;
    logged_in: boolean;
    owner_count: number;
    context_fresh: boolean;
    login_in_progress: boolean;
    bind_in_progress: boolean;
    last_event: string;
  };
}
interface Receipt {
  channel: string;
  push_id: string;
  status: string;
  sent_at: string;
  error?: string;
}
type Action = 'qrcode' | 'bind' | 'poll' | 'logout';
const emit = defineEmits<{ refresh: [] }>();
const status = ref<Status>();
const state = computed(() => status.value?.ilink);
const receipts = ref<Receipt[]>([]);
const busy = ref<Action | 'send' | 'preview' | ''>('');
const qr = ref('');
const note = ref('');
const error = ref('');
const confirming = ref(false);
const waiting = ref<'login' | 'bind' | ''>('');
const labels = computed<Record<string, string>>(() => ({
  feishu: tx('飞书'), wecom: tx('企业微信'), email: tx('邮箱'), ilink: tx('微信 ClawBot'), dry_run: tx('未配置渠道'),
}));
const rows = computed(() => {
  const s = state.value;
  if (!s) return [];
  return [
    { label: tx('桥接脚本'), ok: s.bridge_ready, value: s.bridge_ready ? tx('就绪') : tx('请在上方填写 ilink.py 路径并保存') },
    { label: tx('微信登录'), ok: s.logged_in, value: s.logged_in ? tx('已扫码登录') : tx('未登录') },
    { label: tx('绑定白名单'), ok: s.owner_count > 0, value: s.owner_count ? tx('已绑定 {0} 位接收人', s.owner_count) : tx('未绑定') },
    { label: tx('主动推送会话'), ok: s.context_fresh, value: s.context_fresh ? tx('会话有效（约 4.5 小时窗口）') : tx('未激活或已过期') },
  ];
});

let timer: ReturnType<typeof setTimeout> | undefined;
let revision = 0;
let disposed = false;
function stopPolling() {
  clearTimeout(timer);
  revision++;
}
function schedule() {
  if (!disposed && waiting.value) timer = setTimeout(refresh, 2000);
}
async function refresh() {
  stopPolling();
  const id = revision;
  try {
    const next = await call<Status>('/push/status');
    if (disposed || id !== revision) return;
    status.value = next;
    error.value = '';
    const s = next.ilink;
    if (s.login_in_progress) waiting.value = 'login';
    else if (s.bind_in_progress && !s.owner_count) waiting.value = 'bind';
    else if (waiting.value) {
      const login = waiting.value === 'login';
      waiting.value = '';
      qr.value = '';
      note.value = '';
      if (s.last_event === 'driver_locked') error.value = tx('检测到后台轮询正在占用会话锁，请先停止后台 watch 再绑定');
      else if (login && s.logged_in && s.last_event !== 'login_failed') note.value = tx('微信登录成功');
      else if (!login && s.owner_count) note.value = tx('微信已绑定');
      else error.value = login ? tx('登录未完成，请重新扫码') : tx('绑定未完成，请重新开启绑定');
    }
    schedule();
  } catch (e) {
    if (disposed || id !== revision) return;
    error.value = friendlyError(e);
    schedule();
  }
}
async function act(action: Action) {
  stopPolling();
  busy.value = action;
  confirming.value = false;
  error.value = note.value = '';
  if (action === 'qrcode') {
    qr.value = '';
    waiting.value = '';
  }
  try {
    const data = await call<{ success: boolean; message: string; qr_data_url?: string; status?: Status }>(
      '/push/ilink/' + action, 'POST',
    );
    if (disposed) return;
    if (data.success) note.value = tx(data.message);
    else error.value = tx(data.message);
    if (action === 'qrcode' || action === 'bind') {
      qr.value = data.qr_data_url ?? '';
      waiting.value = action === 'bind' ? 'bind' : 'login';
      schedule();
    } else if (data.status) {
      status.value = data.status;
    } else {
      qr.value = waiting.value = '';
      receipts.value = [];
      await refresh();
      emit('refresh');
    }
  } catch (e) {
    error.value = friendlyError(e);
    if (action === 'logout') qr.value = waiting.value = '';
    schedule();
  } finally {
    busy.value = '';
  }
}
async function test(dry: boolean) {
  busy.value = dry ? 'preview' : 'send';
  receipts.value = [];
  confirming.value = false;
  error.value = '';
  try {
    receipts.value = (await call<{ results: Receipt[] }>('/push/test', 'POST', { dry_run: dry })).results;
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    busy.value = '';
  }
}
defineExpose({ refresh });
onMounted(refresh);
onBeforeUnmount(() => {
  disposed = true;
  stopPolling();
});
</script>

<template>
  <section>
    <h2>{{ tx('测试推送') }}</h2>
    <p class="mute">{{ tx('测试预警会发往所有已保存的渠道。试运行只预览，不发送消息。') }}</p>
    <div v-if="status" class="flex small mute">
      <span v-for="(ready, channel) in status.channels" :key="channel" class="flex">
        <i class="dot" :class="ready ? 'on' : 'off'" />{{ labels[channel] }} · {{ ready ? tx('就绪') : tx('未就绪') }}
      </span>
    </div>
    <div class="flex">
      <button type="button" class="btn main" :disabled="!!busy || !!waiting" @click="test(false)">{{ busy === 'send' ? tx('正在发送') : tx('发送测试预警') }}</button>
      <button type="button" class="btn" :disabled="!!busy" @click="test(true)">{{ tx('试运行预览') }}</button>
    </div>
    <div v-if="receipts.length" role="status" class="receipts">
      <p v-for="r in receipts" :key="r.push_id" :class="{ fault: r.error }">
        {{ labels[r.channel] ?? r.channel }} · {{ r.status }} · <time>{{ r.sent_at }}</time>
        <span v-if="r.error"> · {{ tx(r.error) }}</span>
      </p>
    </div>
  </section>

  <section>
    <h2>{{ tx('微信 ClawBot（官方 iLink）') }}</h2>
    <dl v-if="state">
      <div v-for="row in rows" :key="row.label">
        <dt>{{ row.label }}</dt>
        <dd><i class="dot" :class="row.ok ? 'on' : 'off'" />{{ row.value }}</dd>
      </div>
    </dl>
    <p v-if="state?.owner_count && !state.context_fresh" class="mute">{{ tx('请先在微信向机器人发一条消息，再同步刷新会话。') }}</p>
    <div class="flex">
      <button type="button" class="btn" :disabled="!!busy || !state?.bridge_ready || waiting === 'bind'" @click="act('qrcode')">{{ waiting === 'login' ? tx('刷新二维码') : tx('扫码登录微信') }}</button>
      <button type="button" class="btn" :disabled="!!busy || !!waiting || !state?.bridge_ready || !state.logged_in || !!state.owner_count" @click="act('bind')">{{ tx('开启微信绑定') }}</button>
      <button type="button" class="btn" :disabled="!!busy || !!waiting || !state?.bridge_ready || !state.logged_in || !state.owner_count" @click="act('poll')">{{ busy === 'poll' ? tx('正在同步') : tx('同步消息并刷新会话') }}</button>
    </div>
    <p v-if="!state?.owner_count && state?.logged_in" class="small mute">{{ tx('绑定窗口内，第一位给机器人发消息的人将成为预警接收人。') }}</p>
    <p v-if="note || waiting || busy === 'qrcode'" role="status" class="flex">
      <i v-if="waiting || busy === 'qrcode'" class="dot run" />
      {{ note || (waiting === 'bind' ? tx('微信绑定进行中，请向机器人发送一条消息') : tx('正在等待扫码登录')) }}
    </p>
    <img v-if="qr.startsWith('data:image/')" :src="qr" :alt="tx('微信登录二维码')" width="200" height="200" />
    <a v-else-if="qr.startsWith('https://')" class="quiet" :href="qr" target="_blank" rel="noopener noreferrer">{{ tx('打开二维码链接，用手机微信扫码') }}</a>
    <div v-if="confirming" class="flex">
      <p>{{ tx('将删除本机微信登录凭证、接收人和会话记录，确认清除？') }}</p>
      <button type="button" class="btn" @click="act('logout')">{{ tx('确认清除') }}</button>
      <button type="button" class="quiet" @click="confirming = false">{{ tx('取消') }}</button>
    </div>
    <button v-else type="button" class="quiet clear" :disabled="!!busy" @click="confirming = true">{{ tx('清除本机微信绑定') }}</button>
  </section>
  <p v-if="error" role="alert" class="fault">{{ error }} <button type="button" class="quiet" @click="refresh">{{ tx('刷新状态') }}</button></p>
</template>

<style scoped>
section { display: flex; flex-direction: column; gap: 16px; margin: 32px 0; padding-top: 28px; border-top: 1px solid var(--line); }
dl, dd { margin: 0; }
dl div { display: grid; grid-template-columns: minmax(95px, 32%) 1fr; padding: 8px 0; }
dd { display: flex; align-items: baseline; gap: 10px; color: var(--mute); }
.receipts { display: grid; gap: 8px; font-size: 13px; overflow-wrap: anywhere; }
img { background: white; padding: 10px; border-radius: 12px; object-fit: contain; }
.clear { align-self: flex-start; }
.btn { max-width: 100%; white-space: normal; }
@media (max-width: 480px) {
  dl div { grid-template-columns: 1fr; gap: 4px; }
}
</style>
