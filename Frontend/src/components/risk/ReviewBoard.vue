<script setup lang="ts">
/** 风险指挥中心的首页：选好范围，一次交给整条链路上的角色，结果在最右边等人决定。 */
import { computed, nextTick, onMounted, onUnmounted, reactive, ref, watch } from 'vue';
import { friendlyError } from '../../utils/errors';
import { localTime } from '../../utils/history';
import { tr, tx } from '../../utils/i18n';
import { sources as feeds } from '../../utils/inbox';
import {
  CATEGORY, DAYS, KINDS, MAX_MATTERS, SHORT, WHO, emptySkill, backend, isFeed, kindName, matterCount, pick, rank, reads,
  saveScope, savedScope, skills, wire, type Item, type Matter, type Review, type ReviewSource, type Skill,
} from '../../utils/review';
import { clock } from '../../utils/risk';
import AgentAvatar from '../studio/AgentAvatar.vue';
import MatterView from './MatterView.vue';
import ReviewerEditor from './ReviewerEditor.vue';

const props = withDefaults(defineProps<{ shown?: boolean; source?: ReviewSource }>(), { source: () => backend });
const demo = props.source.demo;
const emit = defineEmits<{ import: []; list: [category: string]; open: [alertId: string]; rules: [] }>();

const items = ref<Item[]>([]);
const review = ref<Review | null>(null);
const scope = reactive(demo ? { off: [], who: '' as const, days: 0 } : savedScope());
const loading = ref(true);
const error = ref('');
const running = ref(false);
const seconds = ref(0);
const editing = ref<Skill | null>(null);
const chosen = ref('');
/** 角色 -> 正在做的几件事；以及查完了几件 */
const doing = reactive<Record<string, Record<string, string>>>({});
const finished = reactive<Record<string, number>>({});
let abort: AbortController | undefined;
let timer: ReturnType<typeof setInterval> | undefined;

const kinds = computed(() => [...Object.keys(KINDS), ...feeds.value.map((f) => `feed:${f.id}`)]);
const picked = computed(() => pick(items.value, scope));
const matters = computed(() => matterCount(picked.value));
const readers = computed(() => skills.value.filter((s) => rank(s) === 0));
const checkers = computed(() => skills.value.filter((s) => rank(s) === 1));
const chains = computed(() => skills.value.filter((s) => rank(s) === 2));
const live = computed(() => kinds.value.filter((k) => picked.value.some((i) => i.kind === k)));
const works = (s: Skill) => s.enabled && live.value.some((k) => reads(s, k));
/** 选中了内容，却没有角色接 */
const orphans = computed(() => live.value.filter((k) => !readers.value.some((s) => s.enabled && reads(s, k))));
const ORDER = ['HIGH', 'MEDIUM', 'LOW'];
/** 没处理的在前，再按等级 */
const results = computed(() => (review.value?.matters.filter((m) => m.done) ?? []).sort((a, b) => Number(!!a.decided) - Number(!!b.decided) || ORDER.indexOf(a.level) - ORDER.indexOf(b.level)));
const waiting = computed(() => results.value.filter((m) => !m.decided).length);
const matter = computed(() => results.value.find((m) => m.key === chosen.value));
const count = (kind: string) => picked.value.filter((i) => i.kind === kind).length;
const plan = computed(() => (skills.value.length ? props.source.plan?.(picked.value.map((i) => i.alert_id)) : undefined) ?? {});
const problem = computed(() => {
  if (loading.value || running.value) return '';
  if (!items.value.length) return tx('没有待处理的内容。可以导入信息源，或等下一次巡检。');
  if (!matters.value) return tx('这个范围里没有内容，请放宽范围。');
  if (matters.value > MAX_MATTERS) return tx('选中了 {0} 件事，一次最多审查 {1} 件，请缩小范围。', matters.value, MAX_MATTERS);
  if (orphans.value.length) return tx('没有角色负责：{0}。从它右边的圆点拉一条线到角色。', orphans.value.map((k) => kindName(k, feeds.value)).join(tx('、')));
  return plan.value.problem ?? '';
});
const status = (s: Skill): string => {
  if (!s.enabled) return tx('已停用');
  const now = Object.values(doing[s.name] ?? {});
  if (now.length) return now.length > 1 ? tx('正在查 {0} 件', now.length) : tr(now[0]!);
  if (finished[s.name]) return tx('查完 {0} 件', finished[s.name]!);
  if (!rank(s) && !works(s)) return tx('这次没有它的内容');
  return running.value ? tx('等待中') : '';
};
const active = (s: Skill) => Object.keys(doing[s.name] ?? {}).length > 0;

async function load() {
  error.value = '';
  try {
    const [found, last] = await Promise.all([props.source.items(), running.value ? null : props.source.latest(), props.source.prepare()]);
    items.value = found;
    if (!running.value) review.value = last;
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    loading.value = false;
  }
}
async function start() {
  if (running.value) return abort?.abort();
  const mine = (abort = new AbortController());
  const began = Date.now();
  let ended = false;
  error.value = '';
  chosen.value = '';
  for (const box of [doing, finished]) for (const k of Object.keys(box)) delete box[k];
  running.value = true;
  seconds.value = 0;
  timer = setInterval(() => (seconds.value = Math.floor((Date.now() - began) / 1000)), 500);
  try {
    await props.source.run(picked.value.map((i) => i.alert_id), (m) => {
      if (m.type === 'plan') review.value = { review_id: m.review_id, started_at: '', finished: false, matters: m.matters, chain: null };
      else if (m.type === 'work') {
        const now = (doing[m.reviewer] ??= {});
        if (m.doing) now[m.matter] = m.doing;
        else {
          delete now[m.matter];
          if (m.done) finished[m.reviewer] = (finished[m.reviewer] ?? 0) + 1;
        }
      } else if (m.type === 'matter') review.value!.matters = review.value!.matters.map((x) => (x.key === m.matter.key ? m.matter : x));
      else if (m.type === 'done') {
        ended = true;
        review.value = m.review;
      } else {
        ended = true;
        error.value = tr(m.error);
      }
    }, mine.signal);
    if (!ended) error.value = tx('连接中断，没有查完');
  } catch (e) {
    error.value = mine.signal.aborted ? tx('已停止') : friendlyError(e);
  }
  clearInterval(timer);
  for (const k of Object.keys(doing)) delete doing[k];
  running.value = false;
}
defineExpose({ load });
async function decided() {
  await load();
  chosen.value = '';
}
function toggle(kind: string) {
  scope.off = scope.off.includes(kind) ? scope.off.filter((k) => k !== kind) : [...scope.off, kind];
}
if (!demo) watch(scope, () => saveScope({ ...scope }), { deep: true });
watch(() => props.shown, (now) => now && void load());

// ── 连线：从信息源拖到角色就是交给它查，点线断开 ──
const chart = ref<HTMLElement>();
const lines = ref<{ id: string; d: string; go: boolean; cut?: () => void; title?: string }[]>([]);
const drag = ref<{ kind: string; d: string; over: string } | null>(null);
const curve = (x1: number, y1: number, x2: number, y2: number) => `M${x1} ${y1}C${(x1 + x2) / 2} ${y1} ${(x1 + x2) / 2} ${y2} ${x2} ${y2}`;
function draw() {
  const box = chart.value?.getBoundingClientRect();
  if (!box?.width) return;
  const at = (id: string) => chart.value!.querySelector(`[data-n="${CSS.escape(id)}"]`)?.getBoundingClientRect();
  const out: typeof lines.value = [];
  const join = (from: string, to: string, go: boolean, more = {}) => {
    const a = at(from), b = at(to);
    if (a && b) out.push({ id: `${from}>${to}`, go, d: curve(a.right - box.left + 5, a.top + a.height / 2 - box.top, b.left - box.left - 5, b.top + b.height / 2 - box.top), ...more });
  };
  for (const s of readers.value) {
    for (const k of kinds.value) if (reads(s, k)) join(k, s.name, active(s) && live.value.includes(k), { cut: () => connect(k, s, false), title: tx('断开 {0} 和 {1}', kindName(k, feeds.value), s.label) });
    if (s.enabled) join(s.name, checkers.value[0]?.name ?? 'grade', checkers.value.some(active));
  }
  join('grade', 'out', running.value && !!results.value.length);
  lines.value = out;
}
async function connect(kind: string, s: Skill, on: boolean) {
  if (running.value || reads(s, kind) === on) return;
  try {
    await props.source.save({ ...s, covers: wire(s, kind, on) });
  } catch (e) {
    error.value = friendlyError(e);
  }
}
function pull(e: PointerEvent, kind: string) {
  if (running.value) return;
  e.preventDefault();
  const box = chart.value!.getBoundingClientRect(), from = (e.currentTarget as HTMLElement).getBoundingClientRect();
  const move = (m: PointerEvent) => {
    const over = document.elementFromPoint(m.clientX, m.clientY)?.closest<HTMLElement>('[data-reader]')?.dataset.reader ?? '';
    drag.value = { kind, over, d: curve(from.right - box.left, from.top + from.height / 2 - box.top, m.clientX - box.left, m.clientY - box.top) };
  };
  const stop = (up: PointerEvent) => {
    removeEventListener('pointermove', move);
    removeEventListener('pointerup', stop);
    removeEventListener('pointercancel', stop);
    const to = readers.value.find((s) => s.name === drag.value?.over);
    drag.value = null;
    if (to && up.type === 'pointerup') void connect(kind, to, true);
  };
  addEventListener('pointermove', move);
  addEventListener('pointerup', stop);
  addEventListener('pointercancel', stop);
}
let size: ResizeObserver | undefined;
watch([skills, picked, results, running, doing, chosen, () => props.shown, feeds], () => void nextTick(draw), { deep: true, flush: 'post' });
onMounted(() => {
  void load();
  if (typeof ResizeObserver !== 'undefined') (size = new ResizeObserver(draw)).observe(chart.value!);
});
onUnmounted(() => {
  size?.disconnect();
  abort?.abort();
  clearInterval(timer);
});
const names = (keys: string[]) => keys.map((k) => review.value?.matters.find((m) => m.key === k)).filter((m): m is Matter => !!m);
const short = (m: Matter) => m.symbol || m.title.split(/[，：]| HK\$/)[0]!.slice(0, 40);
</script>

<template>
  <div class="view board">
    <MatterView v-if="matter" :key="matter.key" :matter="matter" :feeds="feeds" :running="running" :decide="source.decide" @back="chosen = ''" @decided="decided" @open="emit('open', $event)" />
    <div v-show="!matter" class="home">
      <div class="flex top">
        <h1>{{ demo ? tx('这批消息，一次查完') : tx('这次要审查什么？') }}</h1>
        <span v-if="running" class="mute push" role="status">{{ tx('已用 {0}', clock(seconds * 1000)) }}</span>
        <button type="button" class="btn" :class="{ main: !running, push: !running }" data-test="run" :disabled="!running && (loading || !!problem)" @click="start">{{ running ? tx('停止') : tx('开始审查') }}</button>
      </div>
      <div v-if="!demo" class="flex scope">
        <fieldset :disabled="running"><legend class="small mute">{{ tx('对象') }}</legend><button v-for="[id, name] in WHO" :key="id" type="button" class="chip" :aria-pressed="scope.who === id" @click="scope.who = id">{{ tx(name) }}</button></fieldset>
        <fieldset :disabled="running"><legend class="small mute">{{ tx('时间') }}</legend><button v-for="[n, name] in DAYS" :key="n" type="button" class="chip" :aria-pressed="scope.days === n" @click="scope.days = n">{{ tx(name) }}</button></fieldset>
      </div>
      <p v-if="error" class="fault" role="alert">{{ error }}</p>
      <p v-if="loading" class="small mute" role="status"><i class="dot run" /> {{ tx('加载中') }}</p>
      <p v-else-if="problem" class="small" role="status" data-test="problem">{{ problem }}</p>
      <p v-else-if="!running" class="small mute" role="status" data-test="sum">{{ tx('选中 {0} 条消息，合并成 {1} 件事，由 {2} 个角色一次查完', picked.length, matters, readers.filter(works).length + [...checkers, ...(matters > 1 ? chains : [])].filter((s) => s.enabled).length) }}<template v-if="plan.note">{{ tx('。') }}{{ plan.note }}</template></p>

      <div ref="chart" class="chart">
        <svg class="wires" aria-hidden="true">
          <g v-for="l in lines" :key="l.id" :class="{ go: l.go }"><path :d="l.d" class="wire" /><path v-if="l.cut && !running" :d="l.d" class="hit" @click="l.cut()"><title>{{ l.title }}</title></path></g>
          <path v-if="drag" :d="drag.d" class="wire new" />
        </svg>

        <section>
          <h3>{{ tx('信息源') }}</h3>
          <div class="mid">
            <div v-for="k in kinds" :key="k" class="node src" :class="{ dim: !count(k) }" :data-n="k">
              <input type="checkbox" :checked="!scope.off.includes(k)" :disabled="running" :aria-label="tx('这次审查 {0}', kindName(k, feeds))" @change="toggle(k)" />
              <button type="button" class="grow" :title="tx('逐条查看')" @click="emit('list', isFeed(k) ? 'rss' : CATEGORY[k]!)"><b>{{ kindName(k, feeds) }}</b><span class="small mute">{{ scope.off.includes(k) ? tx('这次不查') : count(k) ? tx('{0} 条', count(k)) : tx('没有内容') }}</span></button>
              <i class="port" :title="tx('拖到右边的角色，交给它查')" @pointerdown="pull($event, k)" />
            </div>
          </div>
          <button type="button" class="quiet small add" @click="emit('import')">{{ tx('＋ 导入信息源') }}</button>
        </section>

        <section>
          <h3>{{ tx('查证') }}</h3>
          <div class="mid">
            <button v-for="s in readers" :key="s.name" type="button" class="node agent" :class="{ run: active(s), dim: !works(s), over: drag?.over === s.name }" :data-n="s.name" :data-reader="s.name" :title="tr(s.description)" @click="editing = s">
              <AgentAvatar :name="s.name" :size="40" :mood="active(s) ? 'busy' : finished[s.name] ? 'happy' : 'idle'" /><span class="grow"><b>{{ tr(s.label) }}</b><span class="small mute">{{ status(s) }}</span></span>
            </button>
          </div>
          <button type="button" class="quiet small add" @click="editing = emptySkill()">{{ tx('＋ 加一个审查角色') }}</button>
        </section>

        <section>
          <h3>{{ tx('复核和定级') }}</h3>
          <div class="mid">
            <button v-for="s in checkers" :key="s.name" type="button" class="node agent" :class="{ run: active(s), dim: !s.enabled }" :data-n="s.name" :title="tr(s.description)" @click="editing = s">
              <AgentAvatar :name="s.name" :size="40" :mood="active(s) ? 'busy' : finished[s.name] ? 'happy' : 'idle'" /><span class="grow"><b>{{ tr(s.label) }}</b><span class="small mute">{{ status(s) || tx('专找漏洞') }}</span></span>
            </button>
            <div class="node" data-n="grade"><b>{{ tx('定级') }}</b><span class="small mute">{{ tx('按固定规则，不由单个角色决定') }}</span></div>
            <button v-for="s in chains" :key="s.name" type="button" class="node agent" :class="{ run: active(s), dim: !s.enabled }" :data-n="s.name" :title="tr(s.description)" @click="editing = s">
              <AgentAvatar :name="s.name" :size="40" :mood="active(s) ? 'busy' : finished[s.name] ? 'happy' : 'idle'" /><span class="grow"><b>{{ tr(s.label) }}</b><span class="small mute">{{ status(s) || tx('看几件事有没有联系') }}</span></span>
            </button>
          </div>
        </section>

        <section class="out">
          <h3>{{ results.length ? tx('等你决定，{0} 件', waiting) : tx('等你决定') }}</h3>
          <div class="mid" data-n="out">
            <p v-if="!results.length" class="node mute">{{ running ? tx('查完一件，出来一件') : tx('审查完的事会列在这里') }}</p>
            <button v-for="m in results" :key="m.key" type="button" class="node res" data-test="matter" :class="{ dim: m.decided }" @click="chosen = m.key">
              <i class="lv" :data-level="m.level">{{ tx(SHORT[m.level] ?? '') }}</i>
              <span class="grow"><b>{{ tr(m.title) }}</b><span class="small mute">{{ m.decided ? tx('已处理') : m.symbol || (m.who === 'party' ? tx('交易对手') : kindName(m.kinds[0]!, feeds)) }}<template v-if="m.relation.length">{{ tx('，') }}{{ m.relation.some((r) => r.includes('直接持有')) ? tx('你直接持有') : tx('和你的持仓有上下游关系') }}</template><template v-if="m.simulated">{{ tx('，') }}{{ tx('模拟数据') }}</template></span></span>
            </button>
          </div>
          <p v-if="review?.started_at && !running" class="small mute add">{{ tx('审查于 {0}', localTime(review.started_at)) }}</p>
        </section>
      </div>

      <section v-if="review?.chain && !running" class="whole" data-test="chain">
        <h2>{{ tx('整条链路') }}</h2>
        <p v-if="review.chain.error" class="fault">{{ tx('链路分析没有完成：{0}', tr(review.chain.error)) }}</p>
        <template v-else>
          <p>{{ review.chain.summary }}</p>
          <div v-for="(l, i) in review.chain.links" :key="i" class="link">
            <p class="flex"><template v-for="(m, j) in names(l.matters)" :key="m.key"><span v-if="j" class="mute">→</span><button type="button" class="chip" @click="chosen = m.key">{{ short(m) }}</button></template><span class="small mute">{{ l.sure ? tx('有依据') : tx('只是推断') }}</span></p>
            <p>{{ l.text }}</p>
          </div>
          <p v-if="!review.chain.links.length" class="mute">{{ tx('没有发现几件事之间有依据的联系。') }}</p>
          <p v-if="names([review.chain.first]).length"><b>{{ tx('先处理：') }}</b><button type="button" class="quiet" @click="chosen = review.chain.first">{{ short(names([review.chain.first])[0]!) }}</button><br />{{ review.chain.first_why }}</p>
        </template>
      </section>
      <p class="small mute foot">{{ tx('点信息源逐条查看，点角色改它的 skill。从信息源右边的圆点拉线到角色，就是交给它查；点一下线就断开。') }}<button v-if="!demo" type="button" class="quiet small" @click="emit('rules')">{{ tx('检测规则') }}</button></p>
    </div>
    <ReviewerEditor v-if="editing" :key="editing.name" :skill="editing" :kinds="kinds.map((k) => [k, kindName(k, feeds)])" :locked="running" :source="source" @close="editing = null" />
  </div>
</template>

<style scoped>
.board { position: relative; }
.home { container-type: inline-size; display: flex; flex-direction: column; gap: 14px; max-width: 1400px; margin: 0 auto; padding: 24px 28px 48px; }
h1 { font-size: 32px; }
.scope { gap: 10px 32px; padding: 12px 0; border-block: 1px solid var(--line); }
fieldset { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; border: 0; }
legend { float: left; margin-right: 4px; }
.chip { padding: 3px 13px; border: 1px solid var(--off); border-radius: 16px; }
.chip:hover { border-color: var(--fg); }
.chip[aria-pressed='true'] { background: var(--fg); border-color: var(--fg); color: var(--bg); }
.chart { position: relative; display: grid; grid-template-columns: minmax(170px, 1fr) minmax(190px, 1.1fr) minmax(190px, 1.1fr) minmax(270px, 1.9fr); gap: 0 clamp(36px, 4cqw, 70px); padding: 20px 24px; border: 1px solid var(--line); border-radius: 18px; background-image: radial-gradient(var(--line) 1.2px, transparent 1.3px); background-size: 22px 22px; }
.chart > section { position: relative; display: flex; flex-direction: column; gap: 12px; min-width: 0; pointer-events: none; }
.chart > section > *, .node { pointer-events: auto; }
.mid { display: flex; flex-direction: column; gap: 10px; margin: auto 0; pointer-events: none !important; }
.wires { position: absolute; inset: 0; width: 100%; height: 100%; }
.wires path { fill: none; stroke-linecap: round; }
.wire { stroke: var(--mute); stroke-width: 2.6; stroke-dasharray: 0.1 7; pointer-events: none; }
.hit { stroke: transparent; stroke-width: 16; cursor: pointer; }
g:has(.hit:hover) .wire { stroke: var(--fg); stroke-width: 4; }
.go .wire, .wire.new { stroke: var(--blue-dot); }
.go .wire { animation: flow 0.5s linear infinite; }
@keyframes flow { to { stroke-dashoffset: -7.1; } }
.node { position: relative; display: block; width: 100%; padding: 9px 14px; border: 1px solid var(--off); border-radius: 14px; background: var(--bg); }
button.node:hover, .src:hover, .node.over { border-color: var(--fg); }
.node.run { border-color: var(--blue-dot); }
.node.dim > * { opacity: 0.5; }
.node b { display: block; font-weight: 500; line-height: 1.4; overflow-wrap: anywhere; }
.node .small { display: block; line-height: 1.4; }
.src, .agent, .res { display: flex; align-items: center; gap: 11px; }
.res { align-items: flex-start; }
.grow { flex: 1; min-width: 0; }
.port { position: absolute; right: -8px; top: calc(50% - 8px); width: 16px; height: 16px; border: 2px solid var(--fg); border-radius: 50%; background: var(--bg); cursor: grab; touch-action: none; opacity: 1 !important; }
.port:hover { background: var(--fg); }
.add { align-self: flex-start; }
.lv { flex: none; width: 26px; border: 1px solid var(--off); border-radius: 6px; font-size: 13px; font-style: normal; font-weight: 600; line-height: 22px; text-align: center; }
.lv[data-level='HIGH'] { background: var(--red-fill); border-color: var(--red-fill); color: #fff; }
.lv[data-level='MEDIUM'] { border-color: var(--fg); }
.lv[data-level='LOW'] { color: var(--mute); }
.whole { display: flex; flex-direction: column; gap: 12px; max-width: 820px; margin-top: 14px; }
.link { padding: 12px 0; border-block: 1px solid var(--line); }
.foot { margin-top: 6px; }
.foot button { margin-left: 8px; }
@container (max-width: 980px) {
  .chart { grid-template-columns: minmax(0, 1fr); gap: 26px; padding: 18px; }
  .wires, .port { display: none; }
}
@media (max-width: 980px) {
  .home { padding: 20px 16px 40px; }
}
@media (prefers-reduced-motion: reduce) { .go .wire { animation: none; } }
</style>
