<script setup lang="ts">
/** 导入：先选怎么接进来，再填那一种需要的内容。 */
import { computed, nextTick, onMounted, ref } from 'vue';
import { tx } from '../../utils/i18n';
import { loadMessages, loadSources, messages, sourceStatus, sources, type Source } from '../../utils/inbox';
import { requested } from '../../utils/risk';
import ImportPanel from './ImportPanel.vue';
import InboxAddress from './InboxAddress.vue';
import SourceDetail from './SourceDetail.vue';
import SourceForm from './SourceForm.vue';

const emit = defineEmits<{ close: []; changed: [] }>();
type Way = 'feed' | 'inbox' | 'file' | 'text';
type Table = 'transactions' | 'payments' | 'companies' | 'holdings';
const WAYS: [Way, string, string][] = [
  ['feed', '订阅链接', '新闻、公告或任何 RSS 地址。有新内容时自动收进来'],
  ['inbox', '公司内部系统', '给你一个专用地址，内部系统把消息发到这里就能收到'],
  ['file', '上传表格', '银行流水、付款指令、监测公司或持仓，支持 Excel 和 CSV'],
  ['text', '粘贴一条消息', '一段新闻或公告，直接发起会诊'],
];
const TABLES: [Table, string, string][] = [
  ['transactions', '银行流水', '检查可疑交易'], ['payments', '付款指令', '付款前检查收款方和金额'],
  ['companies', '监测公司', '跟踪客户和供应商的新闻、公告和财报'], ['holdings', '持仓', '加到「我的」股票里'],
];
const way = ref<Way | ''>('');
const table = ref<Table | ''>('');
/** 正在看的已接入来源 */
const picked = ref('');
const last = (id: string) => messages.value.find((m) => m.source_id === id);
const made = ref<{ source: Source; key: string } | null>(null);
const text = ref('');
const dialog = ref<HTMLDialogElement>();
const title = computed(() =>
  made.value ? tx('已接入 {0}', made.value.source.name)
  : picked.value ? sources.value.find((s) => s.id === picked.value)?.name ?? ''
  : table.value ? tx(TABLES.find(([t]) => t === table.value)![1])
  : way.value ? tx(WAYS.find(([w]) => w === way.value)![1]) : tx('导入'));

function back() {
  if (picked.value) picked.value = '';
  else if (table.value) table.value = '';
  else way.value = '';
}
function saved(source: Source, key: string) {
  made.value = { source, key };
  emit('changed');
}
function show() {
  picked.value = made.value!.source.id;
  made.value = null;
  way.value = '';
}
function consult() {
  const body = text.value.trim();
  if (!body) return;
  requested.value = { event: body, title: body.slice(0, 80) };
}
onMounted(async () => {
  await nextTick();
  dialog.value?.showModal();
  await Promise.all([loadSources(), loadMessages()]).catch(() => {});
});
</script>

<template>
  <dialog ref="dialog" :aria-label="tx('导入')" @close="emit('close')" @click.self="dialog?.close()">
    <div class="body">
      <header class="flex">
        <button v-if="(way || picked) && !made" type="button" class="quiet" @click="back">{{ tx('返回') }}</button>
        <h2>{{ title }}</h2>
        <button type="button" class="quiet push" @click="dialog?.close()">{{ tx('关闭') }}</button>
      </header>

      <template v-if="made">
        <InboxAddress v-if="made.key" :source="made.source" :address="made.key"><button type="button" class="btn main" @click="show">{{ tx('完成') }}</button></InboxAddress>
        <template v-else>
          <p>{{ tx('现有内容只列出。以后每 10 分钟检查一次，有符合条件的新内容就提醒你。') }}</p>
          <button type="button" class="btn main own" @click="show">{{ tx('完成') }}</button>
        </template>
      </template>
      <SourceDetail v-else-if="picked" :id="picked" :key="picked" @gone="picked = ''" />
      <template v-else-if="!way">
        <div class="ways">
          <button v-for="[id, name, about] in WAYS" :key="id" type="button" @click="way = id"><b>{{ tx(name) }}</b><span class="mute">{{ tx(about) }}</span></button>
        </div>
        <section v-if="sources.length">
          <h3>{{ tx('已接入') }}</h3>
          <button v-for="s in sources" :key="s.id" type="button" class="row" data-testid="source" @click="picked = s.id">
            <i class="dot" :class="s.paused ? 'off' : s.last_error ? '' : 'on'" />
            <span class="grow"><b>{{ s.name }}</b><span class="small mute">{{ last(s.id) ? last(s.id)!.title : tx('还没有收到消息') }}</span></span>
            <span class="small mute">{{ sourceStatus(s) }}</span>
          </button>
        </section>
      </template>
      <SourceForm v-else-if="way === 'feed' || way === 'inbox'" :key="way" :kind="way" @saved="saved" @cancel="back" />
      <div v-else-if="way === 'file' && !table" class="ways">
        <button v-for="[id, name, about] in TABLES" :key="id" type="button" @click="table = id"><b>{{ tx(name) }}</b><span class="mute">{{ tx(about) }}</span></button>
      </div>
      <ImportPanel v-else-if="table" :key="table" :kind="table" @changed="emit('changed')" />
      <form v-else class="paste" @submit.prevent="consult">
        <textarea v-model="text" class="field" rows="6" maxlength="2000" :placeholder="tx('粘贴一条新闻或公告')" :aria-label="tx('事件内容')" />
        <button type="submit" class="btn main own" :disabled="!text.trim()">{{ tx('开始会诊') }}</button>
      </form>
    </div>
  </dialog>
</template>

<style scoped>
dialog { width: min(680px, calc(100% - 32px)); max-height: 88dvh; margin: auto; overflow: auto; padding: 0; border: 1px solid var(--line); border-radius: 18px; background: var(--bg); color: var(--fg); }
dialog::backdrop { background: rgba(0, 0, 0, 0.6); }
.body { display: flex; flex-direction: column; gap: 20px; padding: 26px; }
.ways { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.ways button { display: flex; flex-direction: column; gap: 6px; min-height: 118px; padding: 18px; border: 1px solid var(--line); border-radius: 16px; text-align: left; line-height: 1.5; }
.ways button:hover { border-color: var(--fg); }
.ways b { font-size: 17px; font-weight: 500; }
.row { display: flex; align-items: center; gap: 14px; width: 100%; padding: 12px 0; border-bottom: 1px solid var(--line); text-align: left; }
.row:hover b { text-decoration: underline; text-underline-offset: 4px; }
.row b { font-weight: 500; }
.grow { flex: 1; min-width: 0; }
.grow > span { display: block; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
.paste { display: flex; flex-direction: column; gap: 14px; }
.own { align-self: flex-start; }
@media (max-width: 560px) { .ways { grid-template-columns: 1fr; } .ways button { min-height: 0; } .body { padding: 20px; } }
</style>
