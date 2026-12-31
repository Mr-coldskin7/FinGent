<script setup lang="ts">
/** 用自己的话描述策略，助手整理成规则。规则由后端按数据写出来，看到的就是会运行的。 */
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from 'vue';
import type { OwnStrategy, RuleLines } from '../../types/backtest';
import { friendlyError } from '../../utils/errors';
import { lang, tx } from '../../utils/i18n';
import { call } from '../../utils/studio';
import RuleForm from './RuleForm.vue';

const props = defineProps<{ strategy?: OwnStrategy }>();
const emit = defineEmits<{ saved: [name: string]; close: [] }>();

interface Turn { role: 'user' | 'assistant'; text: string }
interface Drafted { reply: string; spec: Record<string, unknown> | null; lines: RuleLines | null }
const EXAMPLES = ['20 日均线上穿 60 日均线买入，跌破 20 日均线卖出', 'RSI 低于 30 买半仓，高于 70 卖出，亏 8% 止损', '突破 60 日新高并且放量时买入，从 20 日高点回落 10% 卖出'];

const dialog = ref<HTMLDialogElement>();
const thread = ref<HTMLElement>();
const turns = ref<Turn[]>([]);
const text = ref('');
const spec = ref<Record<string, unknown> | null>(props.strategy?.spec ?? null);
const lines = ref<RuleLines | null>(props.strategy?.lines ?? null);
const name = ref(props.strategy?.label ?? '');
const busy = ref<'' | 'draft' | 'save'>('');
const error = ref('');
/** 两种方式改的是同一份规则，可以来回切换 */
const way = ref<'talk' | 'form'>('talk');
let timer: ReturnType<typeof setTimeout> | undefined;
let asked = 0;
/** 不调用模型：后端检查填的内容，并写出会运行的规则 */
function formChanged(next: Record<string, unknown>) {
  clearTimeout(timer);
  const turn = ++asked;
  checked.value = false;
  timer = setTimeout(async () => {
    try {
      const out = await call<{ spec: Record<string, unknown>; lines: RuleLines }>('/strategies/check', 'POST', { ...next, name: name.value.trim() || tx('我的策略') });
      if (turn !== asked) return;
      spec.value = out.spec;
      lines.value = out.lines;
      checked.value = true;
      error.value = '';
    } catch (e) {
      if (turn === asked) error.value = friendlyError(e);
    }
  }, 300);
}
function turnTo(to: 'talk' | 'form') {
  clearTimeout(timer);
  asked++;
  checked.value = true;
  error.value = '';
  way.value = to;
}
onBeforeUnmount(() => clearTimeout(timer));
const checked = ref(true);
const shown = computed(() => lines.value?.[lang.value] ?? []);

async function send() {
  const wish = text.value.trim();
  if (!wish || busy.value) return;
  busy.value = 'draft';
  error.value = '';
  const asked: Turn[] = [...turns.value, { role: 'user', text: wish }];
  try {
    // The current rules go along, so older turns can be left out
    const out = await call<Drafted>('/strategies/draft', 'POST', { turns: asked.slice(-12), current: spec.value });
    turns.value = [...asked, { role: 'assistant', text: out.reply || tx('整理好了。') }];
    text.value = '';
    if (out.spec) {
      spec.value = out.spec;
      lines.value = out.lines;
      if (!props.strategy || !name.value) name.value = String(out.spec.name ?? '');
    }
    await nextTick();
    if (thread.value) thread.value.scrollTop = thread.value.scrollHeight;
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    busy.value = '';
  }
}

async function save() {
  if (!spec.value || !checked.value || !name.value.trim() || busy.value) return;
  busy.value = 'save';
  error.value = '';
  const path = props.strategy ? `/strategies/${props.strategy.name}` : '/strategies';
  try {
    const out = await call<{ name: string }>(path, props.strategy ? 'PUT' : 'POST', { ...spec.value, name: name.value.trim() });
    emit('saved', out.name);
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    busy.value = '';
  }
}
const enter = (e: KeyboardEvent) => {
  if (e.shiftKey || e.isComposing) return;
  e.preventDefault();
  void send();
};
onMounted(() => dialog.value?.showModal());
</script>

<template>
  <dialog ref="dialog" :aria-label="strategy ? tx('修改策略') : tx('新增策略')" @close="emit('close')">
    <div class="flex"><h2>{{ strategy ? tx('修改策略') : tx('新增策略') }}</h2><button type="button" class="quiet push" @click="dialog?.close()">{{ tx('取消') }}</button></div>
    <div class="tabs" role="tablist" :aria-label="tx('新增方式')">
      <button type="button" role="tab" :aria-selected="way === 'talk'" :disabled="!!busy" @click="turnTo('talk')"><i class="dot" />{{ tx('让 Agent 帮我写') }}</button>
      <button type="button" role="tab" :aria-selected="way === 'form'" :disabled="!!busy" data-test="by-hand" @click="turnTo('form')"><i class="dot" />{{ tx('自己设置') }}</button>
    </div>
    <RuleForm v-if="way === 'form'" :spec="spec" @change="formChanged" />
    <div v-else class="talk">
    <p class="small mute">{{ tx('说出什么时候买、什么时候卖。助手会整理成规则，每次会调用一次模型。') }}</p>

    <div v-if="turns.length" ref="thread" class="thread" aria-live="polite">
      <p v-for="(t, i) in turns" :key="i" :class="t.role">{{ t.text }}</p>
    </div>
    <ul v-else-if="!strategy" class="examples">
      <li v-for="e in EXAMPLES" :key="e"><button type="button" @click="text = tx(e)"><i class="dot off" />{{ tx(e) }}</button></li>
    </ul>

    <form class="say" @submit.prevent="send">
      <textarea v-model="text" rows="2" maxlength="2000" autofocus :aria-label="tx('描述策略')" :placeholder="spec ? tx('想改哪里？例如：止损改成 5%') : tx('例如：跌破 200 日均线就清仓')" @keydown.enter="enter" />
      <button type="submit" class="btn" :class="{ main: !spec }" :disabled="!text.trim() || !!busy">{{ busy === 'draft' ? tx('正在整理') : spec ? tx('修改规则') : tx('整理成规则') }}</button>
    </form>
    </div>

    <section v-if="shown.length" data-test="rules">
      <h3>{{ tx('会按这些规则运行') }}</h3>
      <ul class="rules"><li v-for="l in shown" :key="l"><i class="dot on" />{{ l }}</li></ul>
      <p class="small mute">{{ tx('收盘后判断，次日开盘成交。只做多，一次只交易一只股票。') }}</p>
      <form class="flex keep" @submit.prevent="save">
        <input v-model="name" class="field" maxlength="30" :aria-label="tx('策略名称')" :placeholder="tx('策略名称')" />
        <button type="submit" class="btn main" :disabled="!name.trim() || !checked || !!busy">{{ busy === 'save' ? tx('请稍候') : tx('保存并使用') }}</button>
      </form>
    </section>
    <p v-if="error" class="fault" role="alert">{{ error }}</p>
  </dialog>
</template>

<style scoped>
dialog { width: min(720px, calc(100% - 32px)); max-height: 88dvh; margin: auto; overflow: auto; padding: 26px; border: 1px solid var(--line); border-radius: 18px; background: var(--bg); color: var(--fg); }
dialog[open] { display: flex; flex-direction: column; gap: 16px; }
dialog::backdrop { background: rgba(0, 0, 0, 0.6); }
.talk { display: flex; flex-direction: column; gap: 16px; }
.thread { display: flex; flex-direction: column; gap: 10px; max-height: 220px; overflow: auto; }
.thread p { max-width: 88%; white-space: pre-wrap; overflow-wrap: anywhere; }
.thread .user { align-self: flex-end; padding: 8px 14px; border: 1px solid var(--line); border-radius: 14px; }
.thread .assistant { color: var(--mute); }
ul { list-style: none; padding: 0; margin: 0; }
.examples button, .rules li { display: flex; gap: 12px; align-items: baseline; text-align: left; padding: 5px 0; }
.examples button { color: var(--mute); }
.examples button:hover { color: var(--fg); }
.dot { flex: none; }
.say { display: flex; gap: 10px; align-items: flex-end; }
.say textarea { flex: 1; min-width: 0; resize: vertical; padding: 10px 16px; border: 1px solid var(--line); border-radius: 18px; background: var(--bg); color: inherit; font: inherit; }
.say textarea:focus { border-color: var(--fg); }
section { border-top: 1px solid var(--line); padding-top: 16px; }
h3 { margin-bottom: 8px; }
.rules { margin-bottom: 8px; }
.keep { margin-top: 16px; flex-wrap: nowrap; }
.keep input { flex: 1; }
@media (max-width: 560px) { .say, .keep { flex-direction: column; align-items: stretch; } .keep input { flex: none; } }
</style>
