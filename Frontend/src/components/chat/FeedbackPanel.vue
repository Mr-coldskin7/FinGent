<script setup lang="ts">
/** 对最近一条结论反馈：同意 / 不同意 / 纠正（生成规则）/ 复盘历史判断。 */
import { tx } from '../../utils/i18n';
import { computed, ref } from 'vue';
import type { Message } from '../../types/index';
import { agentLabel } from '../../utils/agents';
import { voteLabel } from '../../utils/chat';
import { friendlyError } from '../../utils/errors';
import { call } from '../../utils/studio';

const props = defineProps<{ message: Message; threadId: string | null; userId: string }>();

interface Review {
  current_decision: string;
  reasoning_summary?: string;
  user_feedback?: string;
  inconsistency_warning?: string;
  agent_votes?: Record<string, string>;
  dissenting_agents?: string[];
  outcomes?: { horizon_days: number; agent: string; vote: string; correct: number | null; excess_return: number | null }[];
  recent_history: { created_at: string; final_decision: string; user_feedback?: string }[];
}

const busy = ref(false);
const done = ref('');
const error = ref('');
const correcting = ref(false);
const rule = ref('');
const blamed = ref<string[]>([]);
const review = ref<Review | null>(null);

/** 多角色结论可以指明是哪几个角色判断得对或不对 */
const team = computed<string[]>(() => {
  const list = props.message.raw?.selected_agents;
  return Array.isArray(list) && list.length > 1 ? list : [];
});

async function attempt(work: () => Promise<void>) {
  busy.value = true;
  done.value = error.value = '';
  try {
    await work();
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    busy.value = false;
  }
}

const send = (feedback: 'agree' | 'disagree' | 'correction') =>
  attempt(async () => {
    const data = await call<{ success: boolean; message?: string; error?: string }>('/feedback', 'POST', {
      session_id: props.threadId || '',
      stock_symbol: props.message.stock,
      feedback,
      user_id: props.userId,
      ...(team.value.length ? { agent_names: blamed.value.length ? blamed.value : undefined } : { agent_name: props.message.agentName }),
      ...(feedback === 'correction' ? { rule_text: rule.value.trim() } : {}),
    });
    if (!data.success) throw new Error(data.error || tx('反馈没有保存'));
    done.value = data.message || tx('已记录');
    if (feedback === 'correction') {
      correcting.value = false;
      rule.value = '';
    }
  });

const look = () =>
  attempt(async () => {
    const data = await call<{ success: boolean; review: Review; error?: string }>('/review', 'POST', {
      session_id: props.threadId || undefined, stock_symbol: props.message.stock, user_id: props.userId,
    });
    if (!data.success) throw new Error(data.error || tx('没有可以复盘的记录'));
    review.value = data.review;
  });

const judged = (c: number | null) => (c === 1 ? tx('判断正确') : c === 0 ? tx('判断偏离') : tx('无法判定'));
</script>

<template>
  <div class="feedback">
    <div class="flex">
      <button type="button" class="btn slim" :disabled="busy" @click="send('agree')">{{ tx('同意') }}</button>
      <button type="button" class="btn slim" :disabled="busy" @click="send('disagree')">{{ tx('不同意') }}</button>
      <button type="button" class="btn slim" :disabled="busy" :aria-expanded="correcting" @click="correcting = !correcting">{{ tx('纠正') }}</button>
      <button type="button" class="btn slim" :disabled="busy" @click="look">{{ tx('复盘') }}</button>
      <span v-if="done" class="small mute" role="status">{{ done }}</span>
    </div>
    <details v-if="team.length" class="small">
      <summary class="mute">{{ tx('反馈针对{0}', blamed.length ? blamed.map(agentLabel).join(tx('、')) : tx('整体结论')) }}</summary>
      <div class="seg"><label v-for="a in team" :key="a"><input v-model="blamed" type="checkbox" :value="a" />{{ agentLabel(a) }}</label></div>
    </details>
    <form v-if="correcting" @submit.prevent="send('correction')">
      <textarea v-model="rule" class="field" rows="3" :aria-label="tx('纠正内容')" :placeholder="tx('例如：不要过度解读单日放量。以后分析会遵守这条规则')" />
      <button type="submit" class="btn main" :disabled="busy || !rule.trim()">{{ tx('保存为规则') }}</button>
    </form>
    <p v-if="error" class="fault" role="alert">{{ error }}</p>

    <section v-if="review" class="review">
      <h3>{{ tx('复盘') }}</h3>
      <p>{{ tx('当前结论：{0}', voteLabel(review.current_decision)) }}<template v-if="review.user_feedback">{{ tx('，你的反馈：{0}', review.user_feedback) }}</template></p>
      <p v-if="review.inconsistency_warning" class="fault">{{ review.inconsistency_warning }}</p>
      <p v-if="review.reasoning_summary" class="mute">{{ review.reasoning_summary }}</p>
      <p v-if="Object.keys(review.agent_votes ?? {}).length">{{ tx('投票：{0}', Object.entries(review.agent_votes!).map(([a, v]) => `${agentLabel(a)} ${voteLabel(v)}`).join(tx('，'))) }}</p>
      <p v-if="review.dissenting_agents?.length">{{ tx('与最终结论方向不同：{0}', review.dissenting_agents.map(agentLabel).join(tx('、'))) }}</p>
      <ul v-if="review.outcomes?.length">
        <li v-for="(o, i) in review.outcomes" :key="i">{{ tx('{0} 日，{1}（{2}）：{3}', o.horizon_days, agentLabel(o.agent), voteLabel(o.vote), judged(o.correct)) }}<template v-if="o.excess_return != null">{{ tx('，超额收益 {0}%', (o.excess_return * 100).toFixed(1)) }}</template></li>
      </ul>
      <p v-else class="mute">{{ tx('还没到验证时间，需要等分析之后的若干个交易日。') }}</p>
      <ul v-if="review.recent_history.length">
        <li v-for="(h, i) in review.recent_history" :key="i">{{ h.created_at.slice(0, 10) }} {{ voteLabel(h.final_decision) }}<template v-if="h.user_feedback">（{{ h.user_feedback }}）</template></li>
      </ul>
    </section>
  </div>
</template>

<style scoped>
.feedback { margin-top: 20px; display: flex; flex-direction: column; gap: 12px; }
summary { cursor: pointer; }
.seg { margin-top: 10px; }
form { display: flex; flex-direction: column; align-items: flex-start; gap: 10px; }
textarea { width: 100%; }
.review { display: flex; flex-direction: column; gap: 6px; }
ul { padding-left: 18px; }
</style>
