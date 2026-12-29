<script setup lang="ts">
import { computed, ref, shallowRef, onUnmounted, nextTick } from 'vue'
import { clock, initial, labels, parseReplay, published, type ReplayData, type Risk, type Status } from './model'
import RiskDots from '../components/dots/RiskDots.vue'
import AgentAvatar from '../components/studio/AgentAvatar.vue'
import { lang, tr, tx } from '../utils/i18n'
import { theme, toggleTheme } from '../utils/theme'

const scenes = ['开场', '指挥中心', '关联图谱', '会诊直播', '人工确认', '成绩单', '系统架构']
// embedded: shown inside the FinGent app, which already carries the logo.
const props = defineProps<{ run?: ReplayData; embedded?: boolean }>()
const root = ref<HTMLElement>()
const data = shallowRef<ReplayData>(props.run ?? published ?? initial)
const chapter = ref(0),
  playing = ref(false),
  speed = ref(1),
  elapsed = ref(0),
  selected = ref(0)
const error = ref(''),
  file = ref<HTMLInputElement>(),
  dialog = ref<HTMLDialogElement>()
const evidence = ref<ReplayData['events'][number]>()
const checks = ref<number[]>([]),
  decision = ref<{ status: Status; at: string } | null>(null)
const rule = ref(false),
  pathIndex = ref(0)
const current = computed(() => data.value.alerts[selected.value]!)
const sample = computed(() => data.value.mode === 'sample')
const results = computed(() => data.value.evaluation)
const eventMap = computed(
  () => new Map([...data.value.events, ...(data.value.sources ?? [])].map((e) => [e.id, e])),
)
/** One dot per portfolio: direct first, then indirect, then untouched. */
const portfolios = computed(() =>
  Array.from({ length: data.value.total_portfolios }, (_, i) =>
    i < direct.value.size ? 'on' : i < direct.value.size + indirect.value.size ? 'ring' : '',
  ),
)
/** One dot per evaluated sample, in reading order: right calls, then mistakes. */
const samples = computed(() => {
  const r = results.value
  return r ? [...Array(r.tp + r.tn).fill('on'), ...Array(r.fp + r.fn).fill('ring')] : []
})
const isEvent = (id: string) => data.value.events.some((e) => e.id === id)
const stepDuration = computed(() => Math.min(45, Math.max(8, data.value.steps.length * 3)))
const duration = computed(
  () => [0, Math.max(14, data.value.alerts.length * 3), 7, stepDuration.value, 0, 0, 0][chapter.value]!,
)
const progress = computed(() => (duration.value ? Math.min(1, elapsed.value / duration.value) : 1))
const time = computed(() => {
  const { events, alerts, steps, pushes } = data.value
  const first = Date.parse(events[0]!.occurred_at)
  const lastAlert = Date.parse(alerts[alerts.length - 1]!.at)
  const end = Math.max(lastAlert, Date.parse(steps[steps.length - 1]?.at ?? alerts[alerts.length - 1]!.at))
  const from = Math.min(lastAlert, Date.parse(steps[0]?.at ?? alerts[alerts.length - 1]!.at) - 1000)
  const ratio = progress.value
  switch (chapter.value) {
    case 0:
      return first
    case 1:
      return first + (lastAlert - first) * Math.min(1, ratio * 1.15)
    case 2:
      return lastAlert
    case 3:
      // Real runs finish the consultation before the alert is issued, so start from its first step.
      return from + (end - from) * Math.min(1, ratio * 1.12)
    default:
      return Math.max(end, Date.parse(pushes[pushes.length - 1]?.at ?? alerts[alerts.length - 1]!.at))
  }
})
const visible = computed(() => data.value.alerts.filter((a) => Date.parse(a.at) <= time.value))
const steps = computed(() => data.value.steps.filter((s) => Date.parse(s.at) <= time.value))
const voted = computed(() => steps.value.filter((s) => s.vote))
const allHolds = computed(() => visible.value.flatMap((a) => a.affected_holdings))
const direct = computed(
  () => new Set(allHolds.value.filter((h) => h.kind === 'direct').map((h) => h.portfolio_id)),
)
const indirect = computed(
  () =>
    new Set(
      allHolds.value
        .filter((h) => h.kind === 'indirect' && !direct.value.has(h.portfolio_id))
        .map((h) => h.portfolio_id),
    ),
)
const paths = computed(() => data.value.paths ?? [])
const activePath = computed(() => paths.value[pathIndex.value])
const pathRisk = computed(() => data.value.alerts.find((a) => a.id === activePath.value?.alert_id))
const records = computed(() => data.value.pushes.filter((p) => p.alert_id === current.value.id))
const actions = ref(new Map<string, { status: Status; at: string }>())
function status(a: Risk) {
  return actions.value.get(a.id)?.status ?? a.status
}
function choose(i: number) {
  selected.value = i
  decision.value = actions.value.get(current.value.id) ?? null
  checks.value =
    status(current.value) === 'CONFIRMED' ? current.value.human_confirm_items.map((_, n) => n) : []
}
function openFile() {
  playing.value = false
  file.value?.click()
}
function inspectAlert(i: number) {
  playing.value = false
  choose(i)
  scrollDetail()
}
function inspectPath(i: number) {
  playing.value = false
  pathIndex.value = i
}
function viewPathAlert() {
  goto(1)
  inspectAlert(data.value.alerts.findIndex((a) => a.id === activePath.value?.alert_id))
}
function undo() {
  actions.value.delete(current.value.id)
  choose(selected.value)
}
function scrollDetail() {
  if (root.value && root.value.clientWidth <= 740)
    nextTick(() => root.value?.querySelector('.alert-detail')?.scrollIntoView?.({ block: 'start' }))
}
function goto(n: number, auto = false) {
  chapter.value = n
  playing.value = auto && n > 0 && n < 4
  elapsed.value = playing.value ? 0 : duration.value
  if (n === 1) choose(0)
  if (n === 2) pathIndex.value = paths.value.length > 1 ? 1 : 0
  if (n === 4) choose(selected.value)
  if (root.value) root.value.scrollTop = 0
}
function toggle() {
  if (playing.value) playing.value = false
  else if (chapter.value >= 1 && chapter.value <= 3) {
    if (progress.value === 1) goto(chapter.value, true)
    else playing.value = true
  } else goto(1, true)
}
function reset() {
  actions.value.clear()
  rule.value = false
  choose(0)
  goto(0)
}
const timer = window.setInterval(() => {
  if (!playing.value || document.hidden) return
  const prev = visible.value.length
  const previousSteps = steps.value.length
  elapsed.value += speed.value / 10
  if (chapter.value === 1 && visible.value.length > prev) choose(visible.value.length - 1)
  if (chapter.value === 3 && steps.value.length > previousSteps)
    nextTick(() => {
      const list = root.value?.querySelector('.investigation')
      if (list) list.scrollTop = list.scrollHeight
    })
  if (elapsed.value >= duration.value) {
    if (chapter.value === 1)
      choose(
        data.value.alerts.findIndex(
          (a) => a.id === (data.value.pushes[0]?.alert_id ?? data.value.alerts[0]!.id),
        ),
      )
    goto(chapter.value + 1, true)
  }
}, 100)
onUnmounted(() => clearInterval(timer))
function openSource(id: string) {
  playing.value = false
  evidence.value = eventMap.value.get(id)
  dialog.value?.showModal()
}
function decide(status: Status) {
  if (status === 'CONFIRMED' && checks.value.length !== current.value.human_confirm_items.length) return
  decision.value = { status, at: new Date().toISOString() }
  actions.value.set(current.value.id, decision.value)
}
function download() {
  const a = current.value
  const linkedSteps = data.value.steps.filter((s) => s.alert_id === a.id)
  const ids = new Set([a.event_id, ...a.evidence, ...linkedSteps.flatMap((s) => s.evidence)])
  const report = {
    title: '风控复核报告',
    mode: data.value.mode,
    run_id: data.value.run_id,
    local_review: decision.value,
    checked_items: checks.value.map((i) => a.human_confirm_items[i]),
    original_alert: a,
    status: status(a),
    sources: [...eventMap.value.values()].filter((e) => ids.has(e.id)),
    steps: linkedSteps,
    pushes: records.value,
    follow_up: a.action_recommendations,
    note: '回放中的本地操作，不触发实际交易或消息发送。',
  }
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }))
  link.download = 'FinGent-' + a.id.replace(/[^A-Za-z0-9_-]/g, '_') + '-report.json'
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 1500)
}
async function load() {
  const f = file.value?.files?.[0]
  if (!f) return
  playing.value = false
  try {
    if (f.size > 5 * 1024 * 1024) throw Error('回放文件需小于 5 MB')
    const incoming = parseReplay(JSON.parse(await f.text()))
    data.value = incoming
    error.value = ''
    reset()
  } catch (e) {
    error.value =
      e instanceof Error && e.message.startsWith('请检查')
        ? e.message
        : tx('无法导入，请选择 5 MB 以内的回放文件（replay.json）。')
  } finally {
    if (file.value) file.value.value = ''
  }
}
/** Real runs log raw tool output; say what came back instead of printing JSON. */
const finding = (text: string) =>
  !/^\s*[[{]/.test(text) ? tr(text) : /"status": ?"error"/.test(text) ? tx('没有取到数据') : tx('已取得数据')
const percent = (n: number, d: number) => (d ? ((100 * n) / d).toFixed(1) + '%' : tx('无样本'))
const arch = [
  ['事件采集', '行情、公告、宏观日历'],
  ['风险关联', '组合穿透、供应链关系'],
  ['Agent 会诊', '证据检索、投票、压力测试'],
  ['人工复核', '推送、确认、报告留痕'],
  ['到期评测', '误报漏报、候选规则审批'],
]
</script>

<template>
  <div ref="root" class="replay">
    <header class="flex">
      <button v-if="!embedded" type="button" class="brand" @click="goto(0)">FinGent</button>
      <span class="mute small">{{ tx('历史事件回放') }}<template v-if="sample">{{ tx('，模拟数据') }}</template></span>
      <div class="flex push small">
        <template v-if="!embedded">
          <button type="button" class="quiet" @click="lang = lang === 'zh' ? 'en' : 'zh'">{{ lang === 'zh' ? 'English' : '中文' }}</button>
          <button type="button" class="quiet" @click="toggleTheme">{{ theme === 'dark' ? tx('白色') : tx('黑色') }}</button>
        </template>
        <button type="button" class="quiet" @click="openFile">{{ tx('导入回放') }}</button>
        <input ref="file" type="file" hidden accept=".json,application/json" @change="load" />
      </div>
    </header>

    <nav class="scenes" :aria-label="tx('跳转到任一幕')">
      <button
        v-for="(name, i) in scenes" :key="name" type="button" :class="{ did: i <= chapter }"
        :aria-current="i === chapter ? 'step' : undefined" @click="goto(i)"
      >
        <i class="dot" :class="i < chapter ? 'on' : i > chapter ? 'off' : playing ? 'run' : 'now'" /><span>{{ tx(name) }}</span>
      </button>
    </nav>

    <main>
      <p v-if="error" class="fault flex" role="alert">{{ tr(error) }}<button type="button" class="quiet push" @click="error = ''">{{ tx('关闭') }}</button></p>

      <section v-if="chapter === 0" class="hero">
        <div>
          <p class="mute"><template v-if="!sample">{{ data.events[0]?.occurred_at.slice(0, 10) }}{{ ' ' }}</template><span class="num">{{ clock(time) }}</span> {{ tx('北京时间') }}</p>
          <h1>{{ tr(data.title) }}</h1>
          <p class="lead">{{ tx('一条消息出来以后，{0} 个客户组合里，哪几个要先看？', data.total_portfolios) }}</p>
          <button type="button" class="btn main start" @click="goto(1, true)">{{ tx('开始回放') }}</button>
        </div>
        <div class="field-dots big" :class="{ many: portfolios.length > 60 }" role="img" :aria-label="tx('{0} 个组合', data.total_portfolios)"><i v-for="(_, i) in portfolios" :key="i" /></div>
      </section>

      <template v-else>
        <div class="top flex">
          <h2>{{ tx(scenes[chapter]!) }}</h2>
          <span class="mute"><span class="num">{{ clock(time) }}</span> {{ tx('北京时间') }}</span>
          <div class="flex push">
            <template v-if="chapter < 4">
              <button type="button" class="btn slim" @click="toggle">{{ playing ? tx('暂停') : progress === 1 ? tx('重播') : tx('继续') }}</button>
              <button type="button" class="btn slim" :aria-label="tx('切换回放速度')" @click="speed = speed === 4 ? 1 : speed * 2">{{ speed }}×</button>
            </template>
            <button v-if="chapter < 6" type="button" class="btn slim" @click="goto(chapter + 1)">{{ tx('下一幕：{0}', tx(scenes[chapter + 1]!)) }}</button>
            <button v-else type="button" class="btn slim" @click="reset">{{ tx('从头再看') }}</button>
          </div>
        </div>
        <div v-if="chapter < 4" class="bar" aria-hidden="true"><i v-for="n in 60" :key="n" :class="{ on: n <= progress * 60 }" /></div>

        <section v-if="chapter <= 2" class="scan">
          <div class="field-dots" :class="{ many: portfolios.length > 60 }" aria-hidden="true"><i v-for="(p, i) in portfolios" :key="i" :class="p" /></div>
          <div class="flex legend">
            <span><b class="num">{{ data.total_portfolios }}</b> {{ tx('个组合') }}</span>
            <span><i class="dot on" /><b class="num">{{ direct.size }}</b> {{ tx('直接受影响') }}</span>
            <span><i class="dot" /><b class="num">{{ indirect.size }}</b> {{ tx('间接受影响') }}</span>
            <span><b class="num">{{ visible.length }}</b> {{ tx('条预警') }}</span>
          </div>
        </section>

        <div v-if="chapter === 1" class="split list">
          <section>
            <h3>{{ tx('收到的预警') }} <span class="mute small">{{ visible.length }} / {{ data.alerts.length }}</span></h3>
            <p v-if="!visible.length" class="mute flex"><i class="dot run" />{{ tx('正在核对事件和持仓') }}</p>
            <button v-for="(a, i) in visible" :key="a.id" type="button" class="item row" :class="{ sel: selected === i }" @click="inspectAlert(i)">
              <span class="grow"><b>{{ tr(a.title) }}</b><span class="small mute">{{ clock(a.at) }}{{ tx('，') }}{{ tx('{0} 条持仓', a.affected_holdings.length) }}{{ tx('，') }}{{ tx(labels[status(a)]) }}</span></span>
              <RiskDots :level="a.risk_level" />
            </button>
          </section>
          <section v-if="visible.length" class="alert-detail">
            <h2>{{ tr(current.title) }}</h2>
            <RiskDots :level="current.risk_level" text />
            <p>{{ tr(current.impact_analysis) }}</p>
            <h3>{{ tx('关联持仓') }}</h3>
            <p class="names"><span v-for="h in current.affected_holdings" :key="h.portfolio_id + h.symbol"><i class="dot" :class="{ on: h.kind === 'direct' }" />{{ tr(h.name) || h.portfolio_id }} <span class="mute">{{ h.symbol }}</span></span></p>
            <h3>{{ tx('建议动作') }}</h3>
            <ul><li v-for="a in current.action_recommendations" :key="a">{{ tr(a) }}</li></ul>
            <h3>{{ tx('证据') }}</h3>
            <button v-for="id in current.evidence" :key="id" type="button" class="quiet source" @click="openSource(id)">{{ tr(eventMap.get(id)?.title) }}</button>
            <button type="button" class="btn" @click="goto(4)">{{ tx('人工复核') }}</button>
          </section>
        </div>

        <div v-if="chapter === 2" class="split">
          <section>
            <h3>{{ tx('风险怎么传过来') }}</h3>
            <p v-if="!paths.length" class="mute">{{ tx('这次回放没有关系路径。') }}</p>
            <button v-for="(path, i) in paths" :key="i" type="button" class="path" :class="{ sel: pathIndex === i }" @click="inspectPath(i)">
              <span v-for="(node, j) in path.nodes" :key="j"><i class="dot" :class="pathIndex === i ? 'on' : 'off'" />{{ tr(node) }}</span>
            </button>
          </section>
          <section>
            <h3>{{ tx('涉及的组合') }}</h3>
            <p>{{ tr(pathRisk?.impact_analysis) || tx('按预警汇总直接与间接持仓。') }}</p>
            <p class="names"><span v-for="(h, i) in pathRisk?.affected_holdings ?? allHolds" :key="i"><i class="dot" :class="{ on: h.kind === 'direct' }" />{{ tr(h.name) || h.portfolio_id }} <span class="mute">{{ h.symbol }}</span></span></p>
            <template v-if="activePath">
              <h3>{{ tx('证据') }}</h3>
              <button v-for="id in activePath.evidence" :key="id" type="button" class="quiet source" @click="openSource(id)">{{ tr(eventMap.get(id)?.title) }}</button>
            </template>
            <button v-if="pathRisk" type="button" class="btn" @click="viewPathAlert">{{ tx('查看这条预警') }}</button>
          </section>
        </div>

        <div v-if="chapter === 3" class="split">
          <section class="investigation" tabindex="0" :aria-label="tx('会诊过程')">
            <h3>{{ tx('会诊过程') }} <span class="mute small">{{ steps.length }} / {{ data.steps.length }}</span></h3>
            <p v-if="!steps.length" class="mute">{{ data.steps.length ? tx('等待第一条数据') : tx('这次回放没有会诊记录。') }}</p>
            <div v-for="(s, i) in steps" :key="i" class="step">
              <AgentAvatar :name="s.agent" :size="40" />
              <div>
                <p><b>{{ tr(s.agent) }}</b> <span class="small mute">{{ clock(s.at) }}{{ tx('，') }}{{ tr(s.tool) }}</span></p>
                <p>{{ finding(s.opinion) }}</p>
                <button v-for="id in s.evidence" :key="id" type="button" class="quiet small source" @click="openSource(id)">{{ tr(eventMap.get(id)?.title) }}</button>
              </div>
            </div>
          </section>
          <section>
            <h3>{{ tx('投票') }}</h3>
            <p v-if="!voted.length" class="mute">{{ tx('还没有人投票') }}</p>
            <div v-for="(s, i) in voted" :key="i" class="vote flex"><i class="dot on" />{{ tr(s.agent) }}<b class="push">{{ tr(s.vote) }}</b></div>
          </section>
        </div>

        <div v-if="chapter === 4" class="split">
          <section>
            <select v-if="data.alerts.length > 1" class="field" :aria-label="tx('当前预警')" :value="selected" @change="choose(+($event.target as HTMLSelectElement).value)">
              <option v-for="(a, i) in data.alerts" :key="a.id" :value="i">{{ tr(a.title) }}</option>
            </select>
            <h2>{{ tr(current.title) }}</h2>
            <div class="flex"><RiskDots :level="current.risk_level" text /><span class="mute">{{ tx(labels[status(current)]) }}</span></div>
            <p>{{ tr(current.impact_analysis) }}</p>
            <h3>{{ tx('建议动作') }}</h3>
            <ul><li v-for="a in current.action_recommendations" :key="a">{{ tr(a) }}</li></ul>
            <h3>{{ tx('推送记录') }}</h3>
            <p v-if="!records.length" class="mute">{{ tx('这条预警没有推送。') }}</p>
            <div v-for="p in records" :key="p.at" class="message"><span class="small mute">{{ clock(p.at) }}{{ tx('，') }}{{ tr(p.channel) }}{{ tx('，') }}{{ tr(p.recipient) }}</span><p>{{ tr(p.message) }}</p></div>
          </section>
          <section>
            <h3>{{ tx('人工确认') }} <span class="mute small">{{ checks.length }} / {{ current.human_confirm_items.length }}</span></h3>
            <label v-for="(item, i) in current.human_confirm_items" :key="i" class="tick"><input v-model="checks" type="checkbox" :value="i" :disabled="status(current) !== 'PENDING'" />{{ tr(item) }}</label>
            <div v-if="status(current) === 'PENDING'" class="actions flex">
              <button type="button" class="btn main" :disabled="checks.length !== current.human_confirm_items.length" @click="decide('CONFIRMED')">{{ tx('确认并生成报告') }}</button>
              <button type="button" class="btn ignore" @click="decide('IGNORED')">{{ tx('忽略') }}</button>
            </div>
            <div v-else class="report">
              <p><b>{{ status(current) === 'CONFIRMED' ? tx('复核报告已生成') : tx('已记录忽略决定') }}</b></p>
              <p class="small mute">{{ decision ? new Date(decision.at).toLocaleString() : tx('原始回放记录') }}</p>
              <div class="flex">
                <button type="button" class="btn main" @click="download">{{ tx('下载报告（JSON）') }}</button>
                <button v-if="decision" type="button" class="quiet" @click="undo">{{ tx('撤回') }}</button>
              </div>
            </div>
            <p class="small mute">{{ tx('这里的操作只留在本页，不会发送消息，也不会交易。') }}</p>
          </section>
        </div>

        <template v-if="chapter === 5">
          <p v-if="!results" class="mute">{{ tx('这次回放没有评测结果。') }}</p>
          <template v-else>
            <section class="scan">
              <div class="field-dots" :class="{ many: samples.length > 60 }" aria-hidden="true"><i v-for="(x, i) in samples" :key="i" :class="x" /></div>
              <div class="flex legend">
                <span><b class="num">{{ samples.length }}</b> {{ sample ? tx('个示意样本') : tx('个样本') }}</span>
                <span><i class="dot on" /><b class="num">{{ results.tp + results.tn }}</b> {{ tx('判断正确') }}</span>
                <span><i class="dot" /><b class="num">{{ results.fp + results.fn }}</b> {{ tx('判断错误') }}</span>
              </div>
            </section>
            <div class="split">
              <section>
                <div class="rate"><span>{{ tx('误报率') }}<small class="mute">{{ tx('没有风险的 {0} 个里，{1} 个报了警', results.fp + results.tn, results.fp) }}</small></span><b class="num">{{ percent(results.fp, results.fp + results.tn) }}</b></div>
                <div class="rate"><span>{{ tx('漏报率') }}<small class="mute">{{ tx('有风险的 {0} 个里，{1} 个没报', results.fn + results.tp, results.fn) }}</small></span><b class="num">{{ percent(results.fn, results.fn + results.tp) }}</b></div>
                <p v-if="sample" class="small mute">{{ tx('示意样本只用来演示算法，没有做过真实历史盲测。') }}</p>
              </section>
              <section>
                <h3>{{ tx('错在哪里') }}</h3>
                <p v-for="e in results.errors" :key="e.id">{{ e.kind === 'FP' ? tx('误报') : tx('漏报') }} {{ e.id }} <span class="mute">{{ tr(e.reason) }}</span></p>
                <h3>{{ tx('候选规则') }}</h3>
                <p>{{ tr(results.candidate) || tx('暂无候选规则') }}</p>
                <button v-if="results.candidate" type="button" class="btn" @click="rule = !rule">{{ rule ? tx('已模拟批准，撤回') : tx('模拟批准') }}</button>
                <p class="small mute">{{ tx('只在本次演示中记录，不会写入正式规则。') }}</p>
              </section>
            </div>
          </template>
        </template>

        <section v-if="chapter === 6">
          <ol class="arch"><li v-for="a in arch" :key="a[0]"><i class="dot on" /><b>{{ tx(a[0]!) }}</b><span class="mute">{{ tx(a[1]!) }}</span></li></ol>
          <div class="flex">
            <a v-if="data.github_url" class="btn main" :href="data.github_url" target="_blank" rel="noopener noreferrer">{{ tx('GitHub 仓库') }}</a>
            <a v-if="data.video_url" class="btn" :href="data.video_url" target="_blank" rel="noopener noreferrer">{{ tx('演示视频') }}</a>
          </div>
        </section>
      </template>
    </main>

    <p class="small mute disclaimer">{{ tr(data.disclaimer ?? '历史事件回放，仅作技术演示，不构成任何投资建议。') }}</p>

    <dialog ref="dialog" :aria-label="tx('证据')" @click.self="dialog?.close()">
      <div v-if="evidence" class="evidence">
        <div class="flex"><span class="small mute">{{ tr(evidence.source) }}</span><button type="button" class="quiet push" @click="dialog?.close()">{{ tx('关闭') }}</button></div>
        <h2>{{ tr(evidence.title) }}</h2>
        <p v-if="isEvent(evidence.id)" class="small mute">{{ tx('发生 {0}，发现 {1}', clock(evidence.occurred_at), clock(evidence.detected_at)) }}</p>
        <p v-else-if="evidence.occurred_at" class="small mute">{{ tx('发布于 {0}', evidence.occurred_at.slice(0, 10)) }}</p>
        <dl><template v-for="(v, k) in evidence.raw_data" :key="k"><dt class="mute">{{ tr(String(k)) }}</dt><dd>{{ typeof v === 'string' ? tr(v) : typeof v === 'object' ? JSON.stringify(v) : v }}</dd></template></dl>
        <a v-if="evidence.source_url" :href="evidence.source_url" target="_blank" rel="noopener noreferrer">{{ tx('查看来源') }}</a>
        <p v-else class="small mute">{{ sample ? tx('模拟证据，没有外部原文') : tx('这条记录没有外部链接') }}</p>
      </div>
    </dialog>
  </div>
</template>

<style scoped src="./replay.css"></style>
