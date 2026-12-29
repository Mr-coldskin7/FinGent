<script setup lang="ts">
import { computed, defineAsyncComponent, onMounted, onUnmounted, reactive, ref, watch } from 'vue';
import type { Message } from './types/index';
import { API_BASE, apiFetch } from './utils/api';
import { applyProgress, failure, readChatStream, toMessage, type ChatProgress } from './utils/chat';
import { friendlyError } from './utils/errors';
import { workflows } from './utils/studio';
import { VIEWS, type View } from './utils/views';
import type { Edge } from './utils/workflow';
import EvidenceModal from './components/EvidenceModal.vue';
import Sidebar from './components/Sidebar.vue';
import TopBar from './components/TopBar.vue';
import ChatView from './components/chat/ChatView.vue';
import MarketPanel from './components/MarketPanel.vue';
import RulesPanel from './components/RulesPanel.vue';
import SettingsPanel from './components/SettingsPanel.vue';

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

const userId = localStorage.getItem('fingent_user_id') || `user_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
localStorage.setItem('fingent_user_id', userId);

const text = ref('');
const messages = ref<Message[]>([]);
const threadId = ref<string | null>(null);
const progress = ref<ChatProgress | null>(null);
const loading = computed(() => !!progress.value);
/** 指定由哪些角色回答；空 = 自动 */
const picked = ref<string[]>([]);
/** 选用的工作流；编排页点“运行”时用画布上的图，只作用于那一次 */
const workflowId = ref(localStorage.getItem('fingent.workflowId') || '');
watch(workflowId, (v) => localStorage.setItem('fingent.workflowId', v));

interface Graph { nodes: string[]; edges: Edge[] }
let abort: AbortController | undefined;

async function send(graph?: Graph) {
  const question = text.value.trim();
  if (!question || loading.value) return;
  const flow = workflows.value.find((w) => w.id === workflowId.value);
  const used = graph ?? (flow && { nodes: flow.nodes.map((n) => n.agent), edges: flow.edges });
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
  const live: ChatProgress = reactive({ stage: 'start', agents: [], startedAt: Date.now() });
  progress.value = live;
  const mine = (abort = new AbortController());

  let answer: Message;
  try {
    const res = await apiFetch(`${API_BASE}/api/v1/chat-stream`, { ...request, signal: mine.signal });
    if (res.ok && res.body) answer = await readChatStream(res.body, (e) => applyProgress(live, e));
    else if (res.status === 404) {
      // older backend without the streaming endpoint
      answer = toMessage(await (await apiFetch(`${API_BASE}/api/v1/chat`, { ...request, signal: mine.signal })).json());
    } else {
      const body = await res.json().catch(() => null);
      const detail = body?.error ?? body?.detail;
      answer = failure(typeof detail === 'string' ? detail : `请求失败（HTTP ${res.status}）`);
    }
  } catch (e) {
    answer = failure(mine.signal.aborted ? '已停止' : friendlyError(e));
  }
  if (abort !== mine) return; // a new conversation started meanwhile
  if (answer.raw?.thread_id) threadId.value = answer.raw.thread_id;
  messages.value.push(answer);
  progress.value = null;
}
const stop = () => abort?.abort();

function newChat() {
  stop();
  abort = undefined;
  progress.value = null;
  messages.value = [];
  threadId.value = null;
  text.value = '';
}
function analyze(symbol: string, name: string) {
  go('chat');
  if (loading.value) return;
  text.value = `分析一下${name}(${symbol})`;
  void send();
}
function runInStudio(question: string, graph: Graph) {
  if (loading.value) return;
  text.value = question;
  void send(graph);
}

const onKey = (e: KeyboardEvent) => {
  if (e.key === 'Escape') menu.value = false;
};
onMounted(() => addEventListener('keydown', onKey));
onUnmounted(() => removeEventListener('keydown', onKey));
</script>

<template>
  <div class="app">
    <Sidebar :current="view" :open="menu" @go="go" @close="menu = false" />
    <main>
      <TopBar :title="VIEWS[view]" @menu="menu = true">
        <button v-if="view === 'chat' && messages.length" type="button" class="btn slim" @click="newChat">新对话</button>
      </TopBar>

      <ChatView
        v-show="view === 'chat'"
        v-model:text="text" v-model:picked="picked" v-model:workflow="workflowId"
        :messages="messages" :progress="progress" :thread-id="threadId" :user-id="userId"
        @send="send()" @stop="stop" @edit="go('studio')"
      />
      <!-- 切走后这几页的内容要保留：进行中的会诊、没保存的画布、回测结果 -->
      <KeepAlive>
        <RiskCenter v-if="view === 'risk'" />
        <AgentStudio v-else-if="view === 'studio'" :loading="loading" :progress="progress" @run="runInStudio" @open-chat="go('chat')" />
        <BacktestPanel v-else-if="view === 'backtest'" />
      </KeepAlive>
      <MarketPanel v-if="view === 'market'" @analyze="analyze" />
      <EvalPanel v-else-if="view === 'eval'" />
      <RulesPanel v-else-if="view === 'rules'" :user-id="userId" />
      <SettingsPanel v-else-if="view === 'settings'" @studio="go('studio')" />
    </main>
  </div>
  <EvidenceModal />
</template>

<style scoped>
.app { height: 100dvh; display: flex; }
main { flex: 1; min-width: 0; min-height: 0; display: flex; flex-direction: column; }
</style>
