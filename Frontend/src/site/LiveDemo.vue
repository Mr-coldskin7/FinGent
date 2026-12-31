<script setup lang="ts">
/** A real, small consultation with live prices: a free daily allowance (site-worker/) or the visitor's own model key, which only goes to its provider. */
import { computed, onBeforeUnmount, ref, watch } from 'vue';
import AgentAvatar from '../components/studio/AgentAvatar.vue';
import { lang } from '../utils/i18n';
import { trend } from '../utils/theme';
import type { Text } from './content';
import { OWN_ROLE, ROLES, readSkill, readView, type Ask, type View } from './live/consult';
import { StockError, facts, loadStock, type Stock } from './live/market';
import { ModelError, PROVIDERS, chat, listModels, type ModelProblem } from './live/model';

const t = (text: Text) => text[lang.value === 'en' ? 1 : 0];

const provider = ref(PROVIDERS[0]!);
const key = ref(''); // memory only: never stored, gone after a reload
const model = ref(provider.value.model);
const models = ref<string[]>([]);
const checking = ref(false);
const keyNote = ref<Text>();
const keyBad = ref(false);

const PROBLEM: Record<ModelProblem, Text> = {
  key: ['服务商不接受这个 Key，请检查有没有填错，或选错了服务商。', 'The provider rejected this key. Check it, and that the right provider is chosen.'],
  quota: ['额度不足，或请求太频繁。', 'Out of credit, or too many requests.'],
  mine: ['你今天的免费次数用完了，明天早上 8 点（北京时间）恢复。也可以在上面换成自己的 Key 继续。', 'You have used today\'s free tries. They return at 00:00 UTC. You can also switch to your own key above.'],
  today: ['今天的免费额度已经被大家用完，明天早上 8 点（北京时间）恢复。也可以在上面换成自己的 Key 继续。', 'Today\'s free allowance is used up. It returns at 00:00 UTC. You can also switch to your own key above.'],
  model: ['服务商不接受这个模型，请换一个模型。', 'The provider did not accept this model. Choose another one.'],
  network: ['连不上服务商，请检查网络后重试。', 'Could not reach the provider. Check your connection and try again.'],
  empty: ['模型没有回答，请重试或换一个模型。', 'The model gave no answer. Try again or choose another model.'],
  other: ['服务商返回了错误。', 'The provider returned an error.'],
};
const explain = (e: unknown): Text => {
  const p = e instanceof ModelError ? e : new ModelError('other');
  const more = p.message && p.why !== 'key' ? ` (${p.message})` : '';
  return [PROBLEM[p.why][0] + more, PROBLEM[p.why][1] + more];
};

watch(provider, (p) => {
  key.value = ''; // a key must never go to another provider
  model.value = p.model;
});
watch([provider, key], () => {
  lookup?.abort(); // an answer for the old key or provider no longer counts
  lookup = undefined;
  checking.value = false;
  models.value = [];
  keyNote.value = undefined;
  keyBad.value = false;
});
let lookup: AbortController | undefined;
async function check() {
  const p = provider.value;
  const k = key.value.trim();
  if (!k) return;
  const mine = (lookup = new AbortController());
  checking.value = true;
  try {
    const found = await listModels(p, k, mine.signal);
    if (mine !== lookup) return;
    models.value = found;
    if (!found.includes(model.value)) model.value = found[0] ?? model.value;
    keyNote.value = [`找到 ${found.length} 个可用模型。`, `${found.length} models available.`];
  } catch (e) {
    if (mine !== lookup) return;
    keyNote.value = explain(e);
    keyBad.value = true;
  } finally {
    if (mine === lookup) checking.value = false;
  }
}

const symbol = ref('NVDA');
const QUICK: [string, Text][] = [['NVDA', ['英伟达', 'Nvidia']], ['0700', ['腾讯', 'Tencent']], ['600519', ['贵州茅台', 'Kweichow Moutai']]];
const question = ref('');
const DEFAULT_QUESTION: Text = ['现在风险大不大？主要风险是什么？', 'How risky is it now, and what is the main risk?'];
const picked = ref(['technical-nerd', 'risk-manager', 'tiktok-auntie']);

const ownOn = ref(false);
const ownName = ref('');
const ownText = ref('');
async function openSkill(e: Event) {
  const input = e.target as HTMLInputElement;
  const file = input.files?.[0];
  input.value = '';
  if (!file) return;
  const skill = readSkill(await file.slice(0, 200_000).text());
  ownText.value = skill.brief;
  ownName.value = skill.name || file.name.replace(/\.\w+$/, '').slice(0, 32);
}

interface Seat { name: string; label: Text; text: string; view: View | null; state: 'run' | 'done' | 'failed'; fault?: Text }
const stock = ref<Stock>();
const seats = ref<Seat[]>([]);
const chair = ref<Seat>();
const running = ref(false);
const fault = ref<Text>();
let stop: AbortController | undefined;

const team = computed(() => [
  ...ROLES.filter((r) => picked.value.includes(r.name)),
  ...(ownOn.value && ownText.value.trim()
    ? [{ name: `own-${ownName.value}`, label: [ownName.value.trim() || '我的角色', ownName.value.trim() || 'My agent'] as Text, own: readSkill(ownText.value).brief }]
    : []),
]);
const FREE_OWN = 2000; // as in site-worker/worker.ts
const calls = computed(() => team.value.length + (team.value.length > 1 ? 1 : 0));
const missing = computed<Text | undefined>(() =>
  provider.value.free ? (!team.value.length ? ['至少选一个角色。', 'Choose at least one agent.'] : ownOn.value && readSkill(ownText.value).brief.length > FREE_OWN ? ['免费体验时，自己的角色最多写 2000 字。用自己的 Key 没有这个限制。', 'With the free allowance your own agent can have at most 2000 characters. With your own key it can be longer.'] : undefined)
    : !key.value.trim() ? ['先填写你自己的 API Key。', 'Enter your own API key first.']
    : !model.value.trim() ? ['点「读取模型」，选一个模型。', 'Load the models and choose one.']
      : !team.value.length ? ['至少选一个角色。', 'Choose at least one agent.'] : undefined);

const STOCK_FAULT: Record<StockError['why'], Text> = {
  code: ['请输入股票代码，例如 NVDA、0700、600519。', 'Enter a stock code, such as NVDA, 0700 or 600519.'],
  missing: ['没有找到这只股票，或它的行情太短。', 'This stock was not found, or has too little price history.'],
  source: ['行情来源暂时连不上，请稍后重试。', 'The price source cannot be reached right now. Try again later.'],
};

async function run() {
  if (running.value || missing.value) return;
  const mine = (stop = new AbortController());
  const p = provider.value;
  const [k, m, l, q] = [key.value.trim(), model.value.trim(), lang.value, question.value.trim() || t(DEFAULT_QUESTION)];
  const roles = team.value;
  running.value = true;
  fault.value = chair.value = stock.value = undefined;
  seats.value = [];
  const speak = async (seat: Seat, ask: Ask) => {
    try {
      await chat(p, k, m, ask, (text) => Object.assign(seat, readView(text)), mine.signal);
      seat.state = 'done';
    } catch (e) {
      seat.state = 'failed';
      seat.fault = mine.signal.aborted ? ['已停止。', 'Stopped.'] : explain(e);
    }
  };
  try {
    const s = (stock.value = await loadStock(symbol.value, mine.signal));
    const about = { facts: facts(s), question: q, lang: l };
    seats.value = roles.map((r) => ({ name: r.name, label: r.label, text: '', view: null, state: 'run' }));
    await Promise.all(roles.map((r, i) => speak(seats.value[i]!, { ...about, role: 'own' in r ? OWN_ROLE : r.name, own: 'own' in r ? r.own : undefined })));
    const said = seats.value.filter((x) => x.state === 'done');
    if (said.length > 1 && !mine.signal.aborted) {
      chair.value = { name: '', label: ['汇总', 'Summary'], text: '', view: null, state: 'run' };
      await speak(chair.value, { ...about, said: said.map((x) => ({ label: t(x.label), text: x.text })) });
    }
  } catch (e) {
    if (!mine.signal.aborted) fault.value = e instanceof StockError ? STOCK_FAULT[e.why] : explain(e);
  } finally {
    running.value = false;
  }
}
onBeforeUnmount(() => {
  stop?.abort();
  lookup?.abort();
});
const getKey = computed<Text>(() => [`到 ${provider.value.name} 领取 Key`, `Get a key from ${provider.value.name}`]);
const cost = computed<Text>(() => provider.value.free ? ['免费体验，不用填 Key。每人每天约 5 次，当天总额度用完为止。', 'Free, no key needed. About 5 tries per person per day, while today\'s allowance lasts.'] : [`会调用模型 ${calls.value} 次，费用记在你的账号上。`, `Makes ${calls.value} model calls, billed to your account.`]);
const source = computed<Text>(() => [`行情来自腾讯，截至 ${stock.value?.asOf}。数字由网页计算，不经过模型。`, `Prices from Tencent, up to ${stock.value?.asOf}. The numbers are calculated by this page, not by a model.`]);

const VIEW: Record<View, Text> = { up: ['看多', 'Positive'], flat: ['中性', 'Neutral'], down: ['看空', 'Negative'] };
const tally = computed(() => (['up', 'flat', 'down'] as View[]).map((v) => ({ v, n: seats.value.filter((s) => s.view === v).length })).filter((x) => x.n));
const pct = (v: number | null, sign = false) => (v === null ? t(['无', 'None']) : `${sign && v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v * 100).toFixed(1)}%`);
const numbers = computed(() => {
  const m = stock.value?.metrics;
  if (!m) return [];
  return [
    { name: t(['近 20 日', '20 days']), value: pct(m.change20, true) },
    { name: t(['近 250 日', '250 days']), value: pct(m.change250, true) },
    { name: t(['年化波动率', 'Yearly volatility']), value: pct(m.volatility) },
    { name: t(['一年最大回撤', 'Largest fall in a year']), value: pct(m.maxDrawdown) },
    { name: t(['单日 95% 风险值', 'One-day 95% VaR']), value: pct(m.var95) },
    { name: 'RSI(14)', value: m.rsi14 === null ? t(['无', 'None']) : m.rsi14.toFixed(0) },
  ];
});
</script>

<template>
  <div class="live">
    <form class="setup" autocomplete="off" @submit.prevent="run">
      <fieldset>
        <legend>{{ t(['1. 接上你的模型', '1. Connect your model']) }}</legend>
        <label>{{ t(['服务商', 'Provider']) }}
          <select v-model="provider" class="field" :disabled="running"><option v-for="p in PROVIDERS" :key="p.id" :value="p">{{ p.free ? t(['免费体验', 'Free try']) : p.name }}</option></select>
        </label>
        <p v-if="provider.free" class="safe">{{ t(['不用 Key。股票、问题和角色设定会经过我们的转发程序，交给 Cloudflare 上的开源模型，我们不保存内容。请不要写个人信息。', 'No key needed. The stock, question and agent description pass through our relay to an open model on Cloudflare. We do not store them. Please leave out personal information.']) }}</p>
        <template v-else>
        <label>API Key
          <input v-model="key" class="field" type="password" name="model-key" autocomplete="off" data-1p-ignore data-lpignore="true" spellcheck="false" :disabled="running" data-test="key" @change="check" />
        </label>
        <p class="small mute"><a :href="provider.keys" target="_blank" rel="noopener noreferrer">{{ t(getKey) }}</a>{{ t(['。有些服务商给新账号免费额度，或提供免费模型，以它们官网为准。', '. Some providers offer free credit or free models; see their website.']) }}</p>
        <label>{{ t(['模型', 'Model']) }}
          <select v-if="models.length" v-model="model" class="field" :disabled="running"><option v-for="m in models" :key="m">{{ m }}</option></select>
          <input v-else v-model="model" class="field" spellcheck="false" :disabled="running" />
        </label>
        <div class="flex"><button type="button" class="btn slim" :disabled="!key.trim() || checking" @click="check">{{ checking ? t(['读取中', 'Loading']) : t(['读取模型', 'Load models']) }}</button><span v-if="keyNote" class="small" :class="{ fault: keyBad }" role="status">{{ t(keyNote) }}</span></div>
        <p class="safe">{{ t(['Key 只留在这个页面的内存里，由浏览器直接发给你选的服务商。它不会经过我们；刷新或关闭页面就清除。', 'Your key stays in this page\'s memory and goes straight from your browser to the provider you choose. It never passes through us. Reloading or closing the page clears it.']) }}</p>
        </template>
      </fieldset>

      <fieldset>
        <legend>{{ t(['2. 选股票和角色', '2. Choose a stock and agents']) }}</legend>
        <label>{{ t(['股票代码', 'Stock code']) }}<input v-model="symbol" class="field" maxlength="12" spellcheck="false" :disabled="running" data-test="symbol" /></label>
        <div class="flex"><button v-for="[c, n] in QUICK" :key="c" type="button" class="btn slim" :disabled="running" @click="symbol = c">{{ t(n) }}</button></div>
        <label>{{ t(['想问什么', 'Your question']) }}<input v-model="question" class="field" maxlength="300" :placeholder="t(DEFAULT_QUESTION)" :disabled="running" /></label>
        <div class="who">
          <label v-for="r in ROLES" :key="r.name" class="tick"><input v-model="picked" type="checkbox" :value="r.name" :disabled="running" /><AgentAvatar :name="r.name" :size="30" />{{ t(r.label) }}</label>
          <label class="tick wide"><input v-model="ownOn" type="checkbox" :disabled="running" data-test="own" /><AgentAvatar :name="`own-${ownName}`" :size="30" />{{ t(['加入自己的角色', 'Add your own']) }}</label>
        </div>
        <div v-if="ownOn" class="own">
          <label>{{ t(['名字', 'Name']) }}<input v-model="ownName" class="field" maxlength="32" :disabled="running" /></label>
          <label>{{ t(['它怎么看股票', 'How it looks at stocks']) }}<textarea v-model="ownText" class="field" rows="4" :disabled="running" :placeholder="t(['写几句话，或打开一份 SKILL.md。例如：只看趋势，从不抄底，说话简短。', 'A few sentences, or open a SKILL.md. For example: follows trends only, never buys a falling stock, speaks briefly.'])" /></label>
          <label class="btn slim file">{{ t(['打开 SKILL.md', 'Open a SKILL.md']) }}<input type="file" accept=".md,.txt" :disabled="running" @change="openSkill" /></label>
        </div>
      </fieldset>
      <div class="go">
        <button v-if="!running" type="submit" class="btn main" :disabled="!!missing" data-test="run">{{ t(['开始分析', 'Start']) }}</button>
        <button v-else type="button" class="btn" @click="stop?.abort()">{{ t(['停止', 'Stop']) }}</button>
        <span class="small mute">{{ missing ? t(missing) : t(cost) }}</span>
      </div>
    </form>

    <div class="result" aria-live="polite" :aria-busy="running">
      <p v-if="fault" class="fault" role="alert">{{ t(fault) }}</p>
      <p v-else-if="running && !stock" class="flex mute"><i class="dot run" />{{ t(['正在取行情', 'Getting prices']) }}</p>
      <div v-else-if="!stock" class="idle"><AgentAvatar :size="150" follow /><p class="mute">{{ t(['分析结果会显示在这里。', 'The analysis appears here.']) }}</p></div>
      <template v-if="stock">
        <div class="head">
          <h3>{{ lang === 'en' && stock.nameEn ? stock.nameEn : stock.name }} <span class="small mute">{{ stock.code }}</span></h3>
          <span class="num">{{ stock.price }}</span><span class="num move" :class="trend(stock.changePct)">{{ pct(stock.changePct, true) }}</span>
        </div>
        <dl class="numbers"><div v-for="n in numbers" :key="n.name"><dt>{{ n.name }}</dt><dd class="num">{{ n.value }}</dd></div></dl>
        <p class="small mute">{{ t(source) }}</p>
        <article v-for="s in seats" :key="s.name" class="seat">
          <AgentAvatar :name="s.name" :size="52" :mood="s.state === 'run' ? 'busy' : 'idle'" />
          <div>
            <h4>{{ t(s.label) }}<span v-if="s.view" class="small">{{ t(VIEW[s.view]) }}</span></h4>
            <p v-if="s.text" class="said">{{ s.text }}</p>
            <p v-else-if="s.state === 'run'" class="mute">{{ t(['正在分析', 'Working']) }}</p>
            <p v-if="s.fault" class="fault">{{ t(s.fault) }}</p>
          </div>
        </article>
        <article v-if="chair" class="seat sum">
          <AgentAvatar :size="52" :mood="chair.state === 'run' ? 'busy' : 'idle'" />
          <div>
            <h4>{{ t(chair.label) }}<span v-for="x in tally" :key="x.v" class="small">{{ t(VIEW[x.v]) }} {{ x.n }}</span></h4>
            <p v-if="chair.text" class="said">{{ chair.text }}</p>
            <p v-else-if="chair.state === 'run'" class="mute">{{ t(['正在汇总', 'Summing up']) }}</p>
            <p v-if="chair.fault" class="fault">{{ t(chair.fault) }}</p>
          </div>
        </article>
        <p v-if="!running && seats.length" class="small mute">{{ t(['由 AI 生成，不构成投资建议。', 'Generated by AI. Not investment advice.']) }}</p>
      </template>
    </div>
  </div>
</template>

<style scoped>
.live { display: grid; grid-template-columns: minmax(0, 400px) minmax(0, 1fr); border: 1px solid var(--line); border-radius: 18px; overflow: clip; }
.setup { display: grid; align-content: start; gap: 30px; padding: 28px; border-right: 1px solid var(--line); }
fieldset { display: grid; gap: 14px; min-width: 0; border: 0; padding: 0; margin: 0; }
legend { font-weight: 600; margin-bottom: 14px; }
fieldset > label, .own > label:not(.file) { display: grid; gap: 6px; font-size: 14px; }
.field { width: 100%; font-size: 16px; }
.safe { border-left: 3px solid var(--fg); padding-left: 12px; font-size: 14px; }
.who { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 2px 12px; font-size: 15px; }
.who .tick { min-height: 44px; gap: 9px; }
.who .wide { grid-column: 1 / -1; }
.own { display: grid; gap: 14px; }
.file { position: relative; justify-self: start; cursor: pointer; }
.file input { position: absolute; inset: 0; opacity: 0; cursor: pointer; font-size: 0; }
.file:focus-within { outline: 2px solid var(--blue-dot); outline-offset: 2px; }
.go { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 16px; }
.result { display: flex; flex-direction: column; min-height: 560px; padding: 28px; }
.idle { margin: auto; display: grid; justify-items: center; gap: 20px; }
.head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 6px 16px; }
.head h3 { margin-right: auto; font: 400 28px/1.2 var(--serif); }
.numbers { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 16px; margin-block: 20px 14px; }
.numbers dt { font-size: 13px; color: var(--mute); }
.numbers dd { margin: 0; font-size: 24px; }
.seat { display: grid; grid-template-columns: 52px minmax(0, 1fr); gap: 18px; padding-block: 20px; margin-top: 20px; border-top: 1px solid var(--line); }
.seat + .seat { margin-top: 0; }
.seat h4 { display: flex; flex-wrap: wrap; gap: 4px 14px; align-items: baseline; font-weight: 600; margin: 0 0 6px; }
.seat h4 .small { font-weight: 400; color: var(--mute); }
.said { white-space: pre-line; overflow-wrap: anywhere; max-width: 68ch; }
.sum { border-top-color: var(--fg); }
@media (max-width: 960px) { .live { grid-template-columns: minmax(0, 1fr); } .setup { border-right: 0; border-bottom: 1px solid var(--line); } .result { min-height: 320px; } }
@media (max-width: 480px) { .setup, .result { padding: 20px 16px; } .seat { grid-template-columns: 36px minmax(0, 1fr); gap: 12px; } .seat .avatar { width: 36px !important; height: 36px !important; } }
</style>
