<script setup lang="ts">
import { computed, ref, shallowRef, onUnmounted, nextTick } from 'vue'
import {
  ArrowRight,
  ArrowUpRight,
  ChevronRight,
  Play,
  Pause,
  Upload,
  RotateCcw,
  Download,
  Radio,
  Check,
  FileText,
  X,
  Network,
  ShieldCheck,
  GitBranch,
  Activity,
  Bell,
  Search,
  Users,
  Eye,
} from 'lucide-vue-next'
import { clock, initial, labels, parseReplay, published, type ReplayData, type Risk, type Status } from './model'
import SignalGlobe from './SignalGlobe.vue'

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
    nextTick(() => root.value?.querySelector('.alert-detail')?.scrollIntoView({ block: 'start' }))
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
        : '无法导入，请选择 5 MB 以内的 v1 回放 JSON。'
  } finally {
    if (file.value) file.value.value = ''
  }
}
const percent = (n: number, d: number) => (d ? ((100 * n) / d).toFixed(1) + '%' : '无样本')
const arch = [
  ['事件采集', '行情 · 公告 · 宏观日历'],
  ['风险关联', '组合穿透 · 供应链关系'],
  ['Agent 会诊', '证据检索 · 投票 · 压力测试'],
  ['人工复核', '推送 · 确认 · 报告留痕'],
  ['到期评测', '误报漏报 · 候选规则审批'],
]
</script>

<template>
  <div ref="root" class="replay">
   <div class="page">
  <header>
    <span v-if="embedded" class="page-title">风险指挥中心</span>
    <template v-else>
    <button class="brand" @click="goto(0)" aria-label="FinGent 首页">
      <svg viewBox="0 0 36 36" width="33" height="33" fill="none">
        <path stroke="currentColor" stroke-width="5.2" d="M5 30V7H31M13 30V15H25M21 30V23H29" /></svg
      >FinGent
    </button>
    <span class="brand-sub">风险指挥中心</span>
    </template>
    <div class="grow"></div>
    <span class="mode"><i />历史事件回放{{ sample ? ' · 模拟数据' : '' }}</span>
    <button class="soft" @click="openFile" title="导入回放"><Upload /> <span>导入回放</span></button>
    <input ref="file" type="file" hidden accept=".json,application/json" @change="load" />
  </header>
  <div v-if="error" role="alert" class="error">
    {{ error }}<button @click="error = ''"><X /></button>
  </div>
  <div :key="chapter" class="stage">
    <section v-if="chapter === 0" class="hero">
      <div class="intro">
        <div class="eyebrow"><Radio /> FINGENT &nbsp; / &nbsp; RISK INTELLIGENCE</div>
        <h1>{{ data.title }}</h1>
        <p>追踪通胀冲击与供应链风险，<br />找出需要优先复核的客户组合。</p>
        <button class="primary start" @click="goto(1, true)">开始这一夜 <ArrowRight /></button>
        <div class="caption">
          <span v-if="!sample">{{ data.events[0]?.occurred_at.slice(0, 10) }}</span><span class="mono"
            >{{ clock(time) }} &nbsp; UTC+8</span
          >
          <span>七幕交互回放</span>
        </div>
      </div>
      <SignalGlobe :stamp="clock(time).slice(0, 5)" />
    </section>
    <section v-else>
      <div class="top">
        <div>
          <div class="eyebrow">0{{ chapter + 1 }} &nbsp; / &nbsp; {{ data.title }}</div>
          <h2>{{ scenes[chapter] }}</h2>
        </div>
        <div class="controls">
          <span class="mono">{{ clock(time) }} <small>UTC+8</small></span>
          <button v-if="chapter < 4" class="soft" @click="toggle">
            <Pause v-if="playing" /><Play v-else />{{ playing ? '暂停' : progress === 1 ? '重播' : '继续' }}
          </button>
          <button
            v-if="chapter < 4"
            class="soft"
            @click="speed = speed === 4 ? 1 : speed * 2"
            aria-label="切换回放速度"
          >
            {{ speed }}×
          </button>
          <button v-if="chapter < 6" class="soft next" @click="goto(chapter + 1)">
            {{ scenes[chapter + 1] }}<ChevronRight />
          </button>
          <button v-else class="soft" @click="reset"><RotateCcw />重新体验</button>
        </div>
      </div>
      <div v-if="chapter < 4" class="progress"><div :style="{ width: progress * 100 + '%' }" /></div>

      <div class="stats" v-if="chapter <= 2">
        <div>
          <span>扫描组合</span><b>{{ data.total_portfolios }}</b>
        </div>
        <div>
          <span>直接影响</span><b class="orange">{{ direct.size }}</b>
        </div>
        <div>
          <span>新增间接风险</span><b class="gold">{{ indirect.size }}</b>
        </div>
        <div>
          <span>累计预警</span><b>{{ visible.length }}</b>
        </div>
      </div>
      <div class="split" v-if="chapter === 1">
        <article>
          <h3>
            <Bell />预警队列 <span class="sub">{{ visible.length }} / {{ data.alerts.length }}</span>
          </h3>
          <p v-if="!visible.length" class="waiting"><Radio />正在核对事件和持仓…</p>
          <button
            v-for="(a, i) in visible"
            :key="a.id"
            class="row"
            :class="{ chosen: selected === i }"
            @click="inspectAlert(i)"
          >
            <div class="line">
              <span class="tag" :class="a.risk_level">{{ labels[a.risk_level] }}</span><small
                class="mono"
                >{{ clock(a.at) }}</small
              ><small>{{ labels[status(a)] }}</small>
            </div>
            <strong>{{ a.title }}</strong><small>{{ a.affected_holdings.length }} 条关联持仓</small>
          </button>
        </article>
        <article class="detail alert-detail" v-if="visible.length">
          <div class="line">
            <span class="tag" :class="current.risk_level">{{ labels[current.risk_level] }}</span><small
              class="mono"
              >{{ current.id }}</small
            ><button class="text" @click="goto(4)">人工复核 <ArrowUpRight /></button>
          </div>
          <h3>{{ current.title }}</h3>
          <p>{{ current.impact_analysis }}</p>
          <h4>关联持仓</h4>
          <div class="chips">
            <span v-for="h in current.affected_holdings" :key="h.portfolio_id + h.symbol"
              >{{ h.name ?? h.portfolio_id }} · {{ h.symbol }}</span
            >
          </div>
          <h4>建议动作</h4>
          <p v-for="a in current.action_recommendations" :key="a">→ {{ a }}</p>
          <h4>证据来源</h4>
          <button v-for="id in current.evidence" :key="id" class="source" @click="openSource(id)">
            <FileText />{{ id }} {{ eventMap.get(id)?.title }}<ArrowUpRight />
          </button>
        </article>
        <article v-else class="waiting"><Activity /> 等待首条预警</article>
      </div>

      <div v-if="chapter === 2" class="split wide">
        <article class="detail">
          <h3><Network />风险传导路径</h3>
          <p>直接持有和间接关联分别统计，同一组合只计一次。</p>
          <button
            v-for="(path, i) in paths"
            :key="i"
            class="path"
            :class="{ chosen: pathIndex === i }"
            @click="inspectPath(i)"
          >
            <span v-for="(node, j) in path.nodes" :key="j"
              ><ArrowRight v-if="j" /><b>{{ node }}</b></span
            >
          </button>
          <p v-if="!paths.length">本次回放未提供关系路径。</p>
          <div v-if="activePath" class="refs">
            <button class="source" v-for="id in activePath.evidence" :key="id" @click="openSource(id)">
              <FileText />{{ id }} · {{ eventMap.get(id)?.title }}
            </button>
          </div>
        </article>
        <article class="detail">
          <h3><Users />关联组合</h3>
          <p>{{ pathRisk?.impact_analysis ?? '按预警汇总直接与间接持仓。' }}</p>
          <div class="chips">
            <span v-for="(h, i) in pathRisk?.affected_holdings ?? allHolds" :key="i"
              >{{ h.name ?? h.portfolio_id }} · {{ h.symbol }}</span
            >
          </div>
          <button class="text link" v-if="pathRisk" @click="viewPathAlert">
            查看预警详情 <ArrowRight />
          </button>
        </article>
      </div>
      <div v-if="chapter === 3" class="split wide">
        <article class="detail investigation" tabindex="0" aria-label="调查记录">
          <h3>
            <Search />调查记录 <small>{{ steps.length }} / {{ data.steps.length }}</small>
          </h3>
          <p v-if="!steps.length">{{ data.steps.length ? '等待调查结果…' : '本次回放没有会诊记录。' }}</p>
          <div v-for="(s, i) in steps" :key="i" class="step">
            <div class="line">
              <small class="mono">{{ clock(s.at) }}</small><strong>{{ s.agent }}</strong
              ><small>{{ s.tool }}</small>
            </div>
            <p>{{ s.opinion }}</p>
            <button v-for="id in s.evidence" :key="id" class="source" @click="openSource(id)">
              {{ id }} <ArrowUpRight />
            </button>
          </div>
        </article>
        <article class="detail">
          <h3><GitBranch />观点与投票</h3>
          <div v-for="(s, i) in voted" :key="i" class="vote">
            <span
              >{{ s.agent }} <small>{{ s.alert_id }}</small></span
            ><b>{{ s.vote }}</b>
          </div>
          <p v-if="!voted.length">暂无投票</p>
        </article>
      </div>

      <div v-if="chapter === 4" class="split">
        <article class="detail">
          <h3><Bell />推送记录</h3>
          <label class="select"
            >当前预警<select
              :value="selected"
              @change="choose(+($event.target as HTMLSelectElement).value)"
            >
              <option v-for="(a, i) in data.alerts" :key="a.id" :value="i">
                {{ a.id }} · {{ a.title }}
              </option>
            </select></label
          >
          <div v-for="p in records" :key="p.at" class="notification">
            <small>{{ p.channel }} · {{ p.recipient }} &nbsp; {{ clock(p.at) }}</small>
            <p class="message">{{ p.message }}</p>
          </div>
          <p v-if="!records.length">此预警没有推送记录。</p>
          <p class="hint">此处仅回放推送记录。复核操作只保留在本页，不会发送消息或执行交易。</p>
        </article>
        <article class="detail">
          <div class="line">
            <span class="tag" :class="current.risk_level">{{ labels[current.risk_level] }}</span><small>{{
              labels[status(current)]
            }}</small>
          </div>
          <h3>{{ current.title }}</h3>
          <p>{{ current.impact_analysis }}</p>
          <h4>处置方案</h4>
          <p v-for="a in current.action_recommendations" :key="a">→ {{ a }}</p>
          <h4>人工确认 · {{ checks.length }} / {{ current.human_confirm_items.length }}</h4>
          <label v-for="(item, i) in current.human_confirm_items" :key="i" class="check"
            ><input
              type="checkbox"
              v-model="checks"
              :value="i"
              :disabled="status(current) !== 'PENDING'"
            />{{ item }}</label
          >
          <div v-if="status(current) === 'PENDING'" class="actions">
            <button
              class="primary"
              :disabled="checks.length !== current.human_confirm_items.length"
              @click="decide('CONFIRMED')"
            >
              <Check />确认并生成报告
            </button>
            <button class="soft" @click="decide('IGNORED')">忽略此预警</button>
          </div>
          <div v-else class="report">
            <h4>
              <ShieldCheck />{{ status(current) === 'CONFIRMED' ? '复核报告已生成' : '已记录忽略决定' }}
            </h4>
            <p>
              {{ data.run_id }} / {{ current.id }} ·
              {{ decision ? new Date(decision.at).toLocaleString() : '原始回放记录' }}
            </p>
            <button class="primary" @click="download"><Download />导出 JSON 报告</button>
            <button v-if="decision" class="text" @click="undo">撤回本地操作</button>
          </div>
        </article>
      </div>

      <template v-if="chapter === 5">
        <template v-if="results">
          <div class="stats">
            <div>
              <span>评测样本{{ sample ? '（示意）' : '' }}</span
              ><b>{{ results.tp + results.tn + results.fp + results.fn }}</b>
            </div>
            <div>
              <span>误报率 · FP / (FP + TN)</span
              ><b class="orange">{{ percent(results.fp, results.fp + results.tn) }}</b>
            </div>
            <div>
              <span>漏报率 · FN / (FN + TP)</span
              ><b class="gold">{{ percent(results.fn, results.fn + results.tp) }}</b>
            </div>
            <div>
              <span>正确预警 / 正确静默</span><b>{{ results.tp }} / {{ results.tn }}</b>
            </div>
          </div>
          <div class="split wide">
            <article class="detail">
              <h3><Eye />典型错误 · 误报 {{ results.fp }} / 漏报 {{ results.fn }}</h3>
              <div class="step" v-for="e in results.errors" :key="e.id">
                <strong>{{ e.kind === 'FP' ? '误报' : '漏报' }} · {{ e.id }}</strong>
                <p>{{ e.reason }}</p>
              </div>
              <p class="hint" v-if="sample">示意样本用于演示计算方法，未经过真实历史盲测。</p>
            </article>
            <article class="detail">
              <h3><GitBranch />候选规则</h3>
              <p>{{ results.candidate || '暂无候选规则' }}</p>
              <button class="primary link" v-if="results.candidate" @click="rule = !rule">
                {{ rule ? '已模拟批准 · 撤回' : '模拟批准规则' }}
              </button>
              <p class="hint">仅在本次演示中记录审批，不会写入生产规则。</p>
            </article>
          </div>
        </template>
        <article class="detail" v-else>尚未导入评测结果，不展示推测数据。</article>
      </template>

      <article v-if="chapter === 6" class="detail end">
        <h3>从事件发现到复盘改进</h3>
        <p>目标架构 · 本页按回放文件还原过程</p>
        <div class="arch">
          <div v-for="(a, i) in arch" :key="i">
            <small>0{{ i + 1 }}</small
            ><strong>{{ a[0] }}</strong>
            <p>{{ a[1] }}</p>
          </div>
        </div>
        <div class="actions">
          <a
            class="primary"
            v-if="data.github_url"
            :href="data.github_url"
            target="_blank"
            rel="noopener noreferrer"
            >GitHub 仓库 <ArrowUpRight
          /></a>
          <a
            class="soft"
            v-if="data.video_url"
            :href="data.video_url"
            target="_blank"
            rel="noopener noreferrer"
            >演示视频 <Play /></a
          ><small v-else>演示视频尚未提供</small>
        </div>
      </article>
    </section>
  </div>
  <footer>
    <nav aria-label="跳转到任一幕">
      <button
        v-for="(name, i) in scenes"
        :key="name"
        :class="{ active: i === chapter }"
        :aria-current="i === chapter ? 'step' : undefined"
        @click="goto(i)"
      >
        <span class="mono">0{{ i + 1 }}</span
        >{{ name }}
      </button>
    </nav>
    <p class="hint disclaimer">
      {{ data.disclaimer ?? '历史事件回放，仅作技术演示，不构成任何投资建议。' }}
    </p>
  </footer>
  <dialog ref="dialog" @click.self="dialog?.close()">
    <div class="detail" v-if="evidence">
      <div class="line">
        <span class="eyebrow">证据 {{ evidence.id }}</span
        ><button class="soft" @click="dialog?.close()" aria-label="关闭证据"><X /></button>
      </div>
      <h3>{{ evidence.title }}</h3>
      <p>{{ evidence.source }}</p>
      <p v-if="isEvent(evidence.id)">
        发生时间 {{ evidence.occurred_at }}<br />发现时间 {{ evidence.detected_at }}
      </p>
      <p v-else>发布日期 {{ evidence.occurred_at || '未记录' }}</p>
      <pre>{{ JSON.stringify(evidence.raw_data, null, 2) }}</pre>
      <a
        v-if="evidence.source_url"
        class="text"
        :href="evidence.source_url"
        target="_blank"
        rel="noopener noreferrer"
        >打开原始来源 <ArrowUpRight
      /></a>
      <small v-else>{{ sample ? '模拟证据，无外部原文' : '本条记录未提供外部链接' }}</small>
    </div>
  </dialog>
   </div>
  </div>
</template>

<style scoped src="./replay.css"></style>
