<script setup lang="ts">
/**
 * 会诊编排：决定选中的角色按什么顺序执行，并可存成常用方案。
 * 同一步并行；后一步能看到前面角色的结论。
 */
import { computed, ref, watch } from 'vue';
import { agentLabel } from '../utils/agents';
import { canMove, loadPlans, moveAgent, savePlans, syncPlan, type Plan } from '../utils/plan';

const selected = defineModel<string[]>('selected', { default: () => [] });
const plan = defineModel<Plan>('plan', { default: () => [] });
defineProps<{ disabled?: boolean }>();

const open = ref(false);
const saved = ref(loadPlans());
const planName = ref('');
const savedNames = computed(() => Object.keys(saved.value));
const summary = computed(() =>
  plan.value.length > 1
    ? plan.value.map((s) => s.map(agentLabel).join('、')).join(' → ')
    : '全部并行',
);

watch(selected, (names) => { plan.value = syncPlan(plan.value, names); });
if (selected.value.length) plan.value = syncPlan(plan.value, selected.value);

function apply(name: string) {
  const p = saved.value[name];
  if (!p) return;
  plan.value = p.map((s) => [...s]);
  selected.value = p.flat();
}

function save() {
  const name = planName.value.trim();
  if (!name || !plan.value.length) return;
  saved.value = { ...saved.value, [name]: plan.value.map((s) => [...s]) };
  savePlans(saved.value);
  planName.value = '';
}

function remove(name: string) {
  const { [name]: _gone, ...rest } = saved.value;
  saved.value = rest;
  savePlans(rest);
}
</script>

<template>
  <div v-if="selected.length > 1 || savedNames.length" class="agent-plan">
    <div class="row">
      <button
        v-if="selected.length > 1"
        type="button"
        class="link"
        :aria-expanded="open"
        :disabled="disabled"
        @click="open = !open"
      >
        {{ open ? '收起' : '调整顺序' }}
      </button>
      <span v-if="selected.length > 1" class="muted">{{ summary }}</span>
      <span v-for="n in savedNames" :key="n" class="preset">
        <button type="button" class="link" :disabled="disabled" @click="apply(n)">{{ n }}</button>
        <button type="button" class="icon" :aria-label="`删除方案 ${n}`" :disabled="disabled" @click="remove(n)">×</button>
      </span>
    </div>

    <div v-if="open && selected.length > 1" class="panel">
      <div v-for="(step, i) in plan" :key="i" class="step">
        <span class="muted">第 {{ i + 1 }} 步</span>
        <span v-for="a in step" :key="a" class="role">
          <button
            type="button"
            class="icon"
            :aria-label="`${agentLabel(a)} 提前一步`"
            :disabled="disabled || !canMove(plan, a, -1)"
            @click="plan = moveAgent(plan, a, -1)"
          >↑</button>
          {{ agentLabel(a) }}
          <button
            type="button"
            class="icon"
            :aria-label="`${agentLabel(a)} 推后一步`"
            :disabled="disabled || !canMove(plan, a, 1)"
            @click="plan = moveAgent(plan, a, 1)"
          >↓</button>
        </span>
      </div>
      <p class="muted hint">同一步同时进行，后一步能看到前面的结论。步骤越多，每步可用时间越短。</p>
      <form class="row" @submit.prevent="save">
        <input v-model="planName" maxlength="20" placeholder="方案名称" aria-label="方案名称" :disabled="disabled" />
        <button type="submit" class="link" :disabled="disabled || !planName.trim()">保存方案</button>
      </form>
    </div>
  </div>
</template>

<style scoped>
.agent-plan { padding: 0 0.35rem 0.45rem; font-size: 0.78rem; color: rgba(255, 255, 255, 0.8); }
.row, .step { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem; }
.panel {
  margin-top: 0.4rem;
  padding: 0.6rem 0.75rem;
  border: 1px solid rgba(255, 255, 255, 0.12);
  border-radius: 0.6rem;
}
.step { padding: 0.25rem 0; }
.role, .preset {
  display: inline-flex;
  align-items: center;
  gap: 0.25rem;
  padding: 0.12rem 0.45rem;
  border: 1px solid rgba(255, 255, 255, 0.16);
  border-radius: 999px;
}
button { background: none; border: 0; cursor: pointer; font-size: inherit; }
.link { color: #fbbf24; padding: 0; }
.icon { color: rgba(255, 255, 255, 0.7); padding: 0 0.2rem; }
button:disabled { opacity: 0.3; cursor: not-allowed; }
input {
  padding: 0.2rem 0.5rem;
  border: 1px solid rgba(255, 255, 255, 0.16);
  border-radius: 0.4rem;
  background: transparent;
  color: inherit;
}
.muted { color: rgba(255, 255, 255, 0.5); }
.hint { margin: 0.35rem 0; }
</style>
