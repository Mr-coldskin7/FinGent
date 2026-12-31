<script setup lang="ts">
/** 刚生成的接收地址：复制、看用法、发一条测试，并等第一条消息到达。 */
import { computed, onMounted, onUnmounted, ref } from 'vue';
import { friendlyError, httpError } from '../../utils/errors';
import { tr, tx } from '../../utils/i18n';
import { inboxAddress, loadMessages, messages, type Source } from '../../utils/inbox';

const props = defineProps<{ source: Source; address: string }>();
const url = computed(() => inboxAddress(props.address));
const sample = computed(() =>
  `curl -X POST '${url.value}' \\\n  -H 'Content-Type: application/json' \\\n  -d '${JSON.stringify({ title: tx('客户甲付款逾期'), text: tx('逾期 30 天，涉及金额 200 万'), url: 'https://intranet/case/1' })}'`);
const copied = ref('');
const error = ref('');
const sending = ref(false);
const first = computed(() => messages.value.find((m) => m.source_id === props.source.id));
async function copy(what: string, text: string) {
  error.value = '';
  try {
    await navigator.clipboard.writeText(text);
    copied.value = what;
  } catch {
    error.value = tx('没能复制，请手动选中');
  }
}
async function send() {
  sending.value = true;
  error.value = '';
  try {
    // Sent as the other system would send it, without the login.
    const res = await fetch(url.value, { method: 'POST', body: JSON.stringify({ title: tx('测试消息'), text: tx('这是一条测试，用来确认地址可以收到消息。') }) });
    if (!res.ok) throw httpError(res.status, (await res.json().catch(() => null))?.detail);
    await loadMessages();
  } catch (e) {
    error.value = tr(friendlyError(e));
  } finally {
    sending.value = false;
  }
}
const poll = () => void loadMessages().catch(() => {});
let timer: ReturnType<typeof setInterval> | undefined;
onMounted(() => (timer = setInterval(poll, 4000)));
onUnmounted(() => clearInterval(timer));
</script>

<template>
  <div class="address">
    <p>{{ tx('把这个地址填到你们系统的 webhook 或通知设置里，它发来的消息会自动收进来。') }}</p>
    <div class="flex line"><code class="grow">{{ url }}</code><button type="button" class="btn" @click="copy('url', url)">{{ copied === 'url' ? tx('已复制') : tx('复制') }}</button></div>
    <p class="small mute">{{ tx('地址里带有密钥，只显示这一次，拿到它的人都能发消息进来。丢了可以在「导入」里换一个新的。') }}</p>
    <details class="fold"><summary>{{ tx('消息格式') }}</summary>
      <pre class="small">{{ sample }}</pre>
      <p class="small mute">{{ tx('也可以直接发一段文字。一次最多 10 条，每分钟最多 60 次。') }}</p>
      <button type="button" class="quiet small" @click="copy('sample', sample)">{{ copied === 'sample' ? tx('已复制') : tx('复制示例') }}</button>
    </details>
    <p class="small mute">{{ tx('对方的机器要能访问到这台服务器。FinGent 只在本机运行时，只有本机的程序能发。') }}</p>
    <p class="flex wait" role="status"><i class="dot" :class="first ? 'on' : 'run'" />{{ first ? tx('已收到：{0}', first.title) : tx('等待第一条消息') }}</p>
    <p v-if="error" class="fault" role="alert">{{ error }}</p>
    <div class="flex"><button type="button" class="btn" :disabled="sending" @click="send">{{ sending ? tx('请稍候') : tx('发一条测试消息') }}</button><slot /></div>
  </div>
</template>

<style scoped>
.address { display: flex; flex-direction: column; gap: 14px; }
.grow { flex: 1; min-width: 0; }
code { padding: 11px 16px; border: 1px solid var(--line); border-radius: 21px; overflow-x: auto; white-space: nowrap; }
pre { margin: 8px 0; padding: 12px 16px; border-radius: 12px; background: var(--soft); overflow-x: auto; }
.wait { padding: 12px 16px; border: 1px solid var(--line); border-radius: 14px; overflow-wrap: anywhere; flex-wrap: nowrap; }
</style>
