<script setup lang="ts">
import { tx } from './utils/i18n';
import { computed, defineAsyncComponent, onMounted, onUnmounted, reactive, ref, watch } from 'vue';
import type { Message } from './types/index';
import { API_BASE, apiFetch } from './utils/api';
import type { User } from './utils/account';
import { failure, newProgress, readChatStream, restoreChat, toMessage, type ChatItem, type ChatProgress } from './utils/chat';
import { friendlyError, httpError } from './utils/errors';
import { getSaved, listSaved, removeSaved, type Saved } from './utils/history';
import { loadMine, mineTab } from './utils/mine';
import { marketTab, type MarketTab } from './utils/news';
import { askPush } from './utils/push';
import { opened, requested } from './utils/risk';
import { openedRun } from './utils/runs';
import { workflows } from './utils/studio';
import { VIEWS, type View } from './utils/views';
import { toGraph, type Graph } from './utils/workflow';
import MessageToast from './components/MessageToast.vue';
import EvidenceModal from './components/EvidenceModal.vue';
import Sidebar from './components/Sidebar.vue';
import TopBar from './components/TopBar.vue';
import ChatView from './components/chat/ChatView.vue';
import MarketPage from './components/market/MarketPage.vue';
import MinePage from './components/mine/MinePage.vue';
import RunsPage from './components/runs/RunsPage.vue';
import RulesPanel from './components/RulesPanel.vue';
import SettingsPanel from './components/settings/SettingsPanel.vue';

const RiskCenter = defineAsyncComponent(() => import('./components/risk/RiskCenter.vue'));
const AgentStudio = defineAsyncComponent(() => import('./components/studio/AgentStudio.vue'));
const BacktestPanel = defineAsyncComponent(() => import('./components/BacktestPanel.vue'));
const EvalPanel = defineAsyncComponent(() => import('./components/EvalPanel.vue'));

const view = ref<View>('chat');
const menu = ref(false);
function go(v: View) {
  view.value = v;
  menu.value = false;
}

const props = defineProps<{ user: User }>();
const userId = props.user.id;

const text = ref('');
const messages = ref<Message[]>([]);
/** 对话页的标题就是第一个问题 */
const title = computed(() => (view.value === 'chat' ? messages.value[0]?.content ?? '' : tx(VIEWS[view.value])));
const threadId = ref<string | null>(null);
const progress = ref<ChatProgress | null>(null);
const loading = computed(() => !!progress.value);
/** 指定由哪些角色回答；空 = 自动 */
const picked = ref<string[]>([]);
/** 选用的工作流；编排页点“运行”时用画布上的图，只作用于那一次 */
const workflowId = ref(localStorage.getItem('fingent.workflowId') || '');
watch(workflowId, (v) => localStorage.setItem('fingent.workflowId', v));

let abort: AbortController | undefined;

async function send(graph?: Graph) {
  const question = text.value.trim();
  if (!question || loading.value) return;
  const flow = workflows.value.find((w) => w.id === workflowId.value);
  const used = graph ?? (flow && toGraph(flow.nodes.map((n) => n.agent), flow.edges));
  const request = {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      user_input: question,
      thread_id: threadId.value,
      user_id: userId,
      ...(used ? { workflow: used } : { agents: picked.value.length ? picked.value : undefined }),
    }),
  };

  text.value = '';
  messages.value.push({ role: 'user', content: question, timestamp: new Date() });
  const live: ChatProgress = reactive(newProgress());
  progress.value = live;
  const mine = (abort = new AbortController());

  let answer: Message;
  try {
    const res = await apiFetch(`${API_BASE}/api/v1/chat-stream`, { ...request, signal: mine.signal });
    if (res.ok && res.body) answer = await readChatStream(res.body, live);
    else if (res.status === 404) {
      // older backend without the streaming endpoint
      answer = toMessage(await (await apiFetch(`${API_BASE}/api/v1/chat`, { ...request, signal: mine.signal })).json());
    } else {
      const body = await res.json().catch(() => null);
      throw httpError(res.status, body?.error ?? body?.detail);
    }
  } catch (e) {
    answer = failure(mine.signal.aborted ? tx('已停止') : friendlyError(e));
  }
  answer.thoughts = { ...live.thoughts };
  if (abort !== mine) return; // a new conversation started meanwhile
  if (answer.raw?.thread_id) threadId.value = answer.raw.thread_id;
  messages.value.push(answer);
  progress.value = null;
  void loadPast();
}
const stop = () => abort?.abort();
/** From the sidebar: back to a running or empty chat, otherwise a new one */
function startChat() {
  if (view.value === 'chat' || !loading.value) newChat();
  go('chat');
}

function newChat() {
  stop();
  abort = undefined;
  progress.value = null;
  messages.value = [];
  threadId.value = null;
  text.value = '';
}

// ── 历史对话：存在后端数据库里 ──
const past = ref<Saved[]>([]);
const pastFailed = ref(false);
const loadPast = async () => {
  try {
    past.value = await listSaved('chat', userId);
    pastFailed.value = false;
  } catch {
    pastFailed.value = true;
  }
};
onMounted(loadPast);
onMounted(loadMine);

async function openChat(id: string) {
  go('chat');
  if (id === threadId.value) return;
  newChat();
  try {
    messages.value = restoreChat(await getSaved<ChatItem>('chat', id, userId));
    threadId.value = id;
  } catch (e) {
    messages.value = [failure(friendlyError(e))];
  }
}
async function removeChat(id: string) {
  try {
    await removeSaved('chat', id, userId);
    if (id === threadId.value) newChat();
  } catch {
    // the list below shows what is really there
  }
  await loadPast();
}
function analyze(symbol: string, name: string) {
  go('chat');
  if (loading.value) return;
  text.value = tx('分析一下{0}({1})', name, symbol);
  void send();
}
function consult(event: Record<string, unknown>, about: string) {
  requested.value = { event, title: about };
  go('risk');
}
function market(tab: MarketTab) {
  marketTab.value = tab;
  go('market');
}
function fromHome(to: MarketTab | 'risk' | 'topics') {
  if (to === 'risk') go('risk');
  else if (to === 'topics') {
    mineTab.value = 'topics';
    go('mine');
  } else market(to);
}
function openAlert(id: string) {
  opened.value = id;
  go('risk');
}
function runInStudio(question: string, graph: Graph) {
  if (loading.value) return;
  text.value = question;
  void send(graph);
}

// Asked for from any page: an alert, a consultation, or connecting a push channel.
watch([opened, requested], ([o, r]) => { if (o || r) go('risk'); }, { flush: 'sync' });
watch(openedRun, (id) => { if (id) go('runs'); }, { flush: 'sync' });
watch(askPush, (on) => { if (on) go('settings'); }, { flush: 'sync' });

const onKey = (e: KeyboardEvent) => {
  if (e.key === 'Escape') menu.value = false;
};
onMounted(() => addEventListener('keydown', onKey));
onUnmounted(() => removeEventListener('keydown', onKey));
</script>

<template>
  <div class="app">
    <Sidebar :current="view" :open="menu" :chats="past" :failed="pastFailed" :chat="view === 'chat' ? threadId : null" :username="user.username" @go="go" @new-chat="startChat" @open-chat="openChat" @remove-chat="removeChat" @close="menu = false" />
    <main>
      <TopBar :title="title" :bare="view === 'chat' && !messages.length" @menu="menu = true">
        <button v-if="view === 'chat'" type="button" class="fresh" @click="newChat"><svg class="glyph" viewBox="0 0 24 24"><path d="M12 5v14M5 12h14" /></svg>{{ tx('新对话') }}</button>
      </TopBar>

      <ChatView
        v-show="view === 'chat'"
        v-model:text="text" v-model:picked="picked" v-model:workflow="workflowId"
        :messages="messages" :progress="progress" :thread-id="threadId" :user-id="userId"
        @send="send()" @stop="stop" @edit="go('studio')" @go="fromHome"
      />
      <!-- 切走后这几页的内容要保留：进行中的会诊、没保存的画布、回测结果 -->
      <KeepAlive>
        <RiskCenter v-if="view === 'risk'" @studio="go('studio')" />
        <AgentStudio v-else-if="view === 'studio'" :loading="loading" :progress="progress" @run="runInStudio" @open-chat="go('chat')" @open-risk="go('risk')" />
        <BacktestPanel v-else-if="view === 'backtest'" />
      </KeepAlive>
      <MinePage v-if="view === 'mine'" @analyze="analyze" @consult="consult" @alert="openAlert" @macro="market('macro')" />
      <MarketPage v-else-if="view === 'market'" @analyze="analyze" @consult="consult" />
      <RunsPage v-else-if="view === 'runs'" :user-id="userId" @chat="openChat" @alert="openAlert" />
      <EvalPanel v-else-if="view === 'eval'" />
      <RulesPanel v-else-if="view === 'rules'" :user-id="userId" />
      <SettingsPanel v-else-if="view === 'settings'" @studio="go('studio')" />
    </main>
  </div>
  <EvidenceModal />
  <MessageToast />
</template>

<style scoped>
.app { height: 100dvh; display: flex; }
.fresh { flex: none; display: flex; align-items: center; gap: 6px; min-height: 38px; padding: 0 12px 0 8px; border-radius: 19px; }
.fresh:hover { background: var(--soft); }
main { flex: 1; min-width: 0; min-height: 0; display: flex; flex-direction: column; }
</style>
