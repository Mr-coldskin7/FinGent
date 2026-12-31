<script setup lang="ts">
/** 智能对话：没有消息时是欢迎页，有消息后是对话。 */
import { tx } from '../../utils/i18n';
import { computed, nextTick, ref, watch } from 'vue';
import type { Message } from '../../types/index';
import { agentLabel } from '../../utils/agents';
import type { ChatProgress } from '../../utils/chat';
import { workflows } from '../../utils/studio';
import AgentPicker from '../AgentPicker.vue';
import InputArea from '../InputArea.vue';
import MessageBubble from '../MessageBubble.vue';
import AgentAvatar from '../studio/AgentAvatar.vue';
import WhoMenu from './WhoMenu.vue';
import FeedbackPanel from './FeedbackPanel.vue';
import ThinkingRow from './ThinkingRow.vue';
import TodayBrief from './TodayBrief.vue';

const text = defineModel<string>('text', { required: true });
const picked = defineModel<string[]>('picked', { required: true });
const workflow = defineModel<string>('workflow', { required: true });
const props = defineProps<{ messages: Message[]; progress: ChatProgress | null; threadId: string | null; userId: string }>();
const emit = defineEmits<{ send: []; stop: []; edit: []; go: [to: 'news' | 'macro' | 'risk' | 'topics'] }>();

const IDEAS = ['分析一下贵州茅台', 'NVDA 最近怎么样', '你们自己看看市场，选一只最感兴趣的股票来分析'];
const list = ref<HTMLElement>();
const start = computed(() => !props.messages.length);
const last = computed(() => props.messages[props.messages.length - 1]);
const who = computed(() => {
  const flow = workflows.value.find((w) => w.id === workflow.value);
  if (flow) return flow.name;
  return picked.value.length ? picked.value.map((n) => agentLabel(n).replace(/ ?[（(].*[）)]$/, '')).join(tx('、')) : '';
});
const placeholder = computed(() => {
  if (last.value?.isClarification) return tx('补充一下上面的问题');
  if (start.value && picked.value.length === 1 && !workflow.value) return tx('问问{0}，例如：分析一下贵州茅台', who.value);
  return tx('输入股票名称、代码或问题');
});

function ask(q: string) {
  text.value = q;
  emit('send');
}

/** 只滚动消息列表。提问后看到底部；答案出来时停在问题处，从头读起。 */
watch(
  () => [props.messages.length, !!props.progress],
  async () => {
    await nextTick();
    const box = list.value;
    if (!box) return;
    const asked = [...box.querySelectorAll<HTMLElement>('.me')].pop();
    const top = props.progress || !asked ? box.scrollHeight : asked.offsetTop - 20;
    box.scrollTo?.({ top, behavior: 'smooth' });
  },
);
/** 过程越来越长时跟到底部，除非用户在往上翻 */
watch(
  () => [props.progress?.log.length, props.progress?.seats.length, Object.keys(props.progress?.thoughts ?? {}).length],
  async () => {
    const box = list.value;
    if (!box || !props.progress || box.scrollHeight - box.scrollTop - box.clientHeight > 160) return;
    await nextTick();
    box.scrollTo?.({ top: box.scrollHeight });
  },
);
</script>

<template>
  <div class="chat" :class="{ start }">
    <div :class="start ? 'stage' : 'talk'">
    <div v-if="start" class="hello">
      <AgentAvatar :name="workflow || picked.length !== 1 ? '' : picked[0]" :size="160" follow />
      <h1>{{ tx('想了解哪只股票？') }}</h1>
    </div>
    <div v-else ref="list" class="msgs" aria-live="polite">
      <div class="column">
        <MessageBubble v-for="(m, i) in messages" :key="i" :message="m" @answer="ask">
          <FeedbackPanel v-if="m === last && !progress && m.stock && !m.failed && !m.isClarification" :message="m" :thread-id="threadId" :user-id="userId" />
        </MessageBubble>
        <ThinkingRow v-if="progress" :progress="progress" />
      </div>
    </div>

    <div class="foot">
      <InputArea v-model="text" :loading="!!progress" :placeholder="placeholder" @send="emit('send')" @stop="emit('stop')">
        <WhoMenu v-model:selected="picked" v-model:workflow="workflow" :label="who" :roles="!start" :disabled="!!progress" @edit="emit('edit')" />
      </InputArea>
      <p v-if="!start" class="small mute note">{{ tx('AI 分析仅供参考，不构成投资建议') }}</p>
      <div v-if="start" class="ideas small">
        <button v-for="q in IDEAS" :key="q" type="button" class="quiet" @click="ask(tx(q))">{{ q.startsWith('你们') ? tx('让他们自己选一只') : tx(q) }}</button>
      </div>
      <AgentPicker v-if="start" v-model:selected="picked" v-model:workflow="workflow" :disabled="!!progress" />
    </div>
    </div>
    <TodayBrief v-if="start" @go="emit('go', $event)" />
    <p v-if="start" class="small mute note">{{ tx('AI 分析仅供参考，不构成投资建议') }}</p>
  </div>
</template>

<style scoped>
.note { padding: 8px 0 0; text-align: center; font-size: 12px; }
.chat { flex: 1; min-height: 0; display: flex; flex-direction: column; }
.chat.start { overflow: auto; }
/* 整块居中，「今天」紧跟在下面，只占一小条 */
.chat.start::before, .chat.start::after { content: ""; flex: 1; min-height: 16px; }
.stage { flex: none; }
.stage .foot { padding-bottom: 0; }
.talk { display: contents; }
.hello { display: flex; flex-direction: column; align-items: center; text-align: center; padding: 0 24px 24px; }
.msgs { position: relative; flex: 1; min-height: 0; overflow: auto; padding: 28px 24px; }
.column { max-width: 760px; margin: 0 auto; display: flex; flex-direction: column; gap: 28px; }
.foot { flex: none; width: 100%; max-width: 808px; margin: 0 auto; padding: 0 24px 20px; }
.chat:not(.start) .foot { padding-top: 10px; }
.ideas { display: flex; flex-wrap: wrap; justify-content: center; gap: 6px 22px; margin: 14px 0 18px; }
@media (max-width: 720px) { .msgs { padding: 20px 16px; } .foot { padding: 0 16px 16px; } }
</style>
