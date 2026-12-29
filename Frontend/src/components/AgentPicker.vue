<script setup lang="ts">
/**
 * 由谁来回答：自动（后端按问题选）/ 点选一个或几个角色 / 用存好的工作流。
 * agents 缺省 = 自动；显式名单 = 只用这些角色（后端契约）。
 */
import { tx } from '../utils/i18n';
import { onMounted, ref } from 'vue';
import { agentLabel } from '../utils/agents';
import { agents, loadAgents, loadWorkflows, workflows } from '../utils/studio';
import AgentAvatar from './studio/AgentAvatar.vue';

const selected = defineModel<string[]>('selected', { default: () => [] });
/** 选用的工作流 id；选用后由工作流决定角色和先后，不再看单独勾选的角色 */
const workflow = defineModel<string>('workflow', { default: '' });
const emit = defineEmits<{ edit: [] }>();
defineProps<{ disabled?: boolean }>();

const loadError = ref('');
const short = (name: string) => agentLabel(name).replace(/ ?[（(].*[）)]$/, '');
const isActive = (name: string) => !workflow.value && selected.value.includes(name);

function toggleAuto() {
  workflow.value = '';
  selected.value = [];
}
function toggle(name: string) {
  workflow.value = '';
  selected.value = selected.value.includes(name) ? selected.value.filter((n) => n !== name) : [...selected.value, name];
}

onMounted(async () => {
  try {
    await loadAgents();
  } catch {
    loadError.value = tx('Agent 列表加载失败（自动模式仍可用）');
    return;
  }
  selected.value = selected.value.filter((n) => agents.value.some((a) => a.name === n));
  try {
    await loadWorkflows();
    // 之前选用的工作流可能已被删除
    if (!workflows.value.some((w) => w.id === workflow.value)) workflow.value = '';
  } catch {
    loadError.value = tx('工作流加载失败');
  }
});
</script>

<template>
  <div class="picker" role="group" :aria-label="tx('由谁来回答')">
    <div class="roster">
      <button
        type="button" class="chip" :class="{ active: !workflow && !selected.length }" :aria-pressed="!workflow && !selected.length"
        :disabled="disabled" :title="tx('按你的问题自动选择合适的角色')" @click="toggleAuto"
      ><AgentAvatar :size="58" />{{ tx('自动') }}</button>
      <button
        v-for="a in agents" :key="a.name" type="button" class="chip" :class="{ active: isActive(a.name) }" :aria-pressed="isActive(a.name)"
        :disabled="disabled" :title="a.description" @click="toggle(a.name)"
      ><AgentAvatar :name="a.name" :size="58" />{{ short(a.name) }}</button>
    </div>
    <div class="flex small mute foot">
      <span v-if="loadError">{{ loadError }}</span>
      <span v-if="!workflow && selected.length > 1">{{ tx('已选 {0} 个，会分别分析再投票', selected.length) }}</span>
      <select v-if="workflows.length" v-model="workflow" class="flow" :aria-label="tx('使用工作流')" :disabled="disabled">
        <option value="">{{ tx('不用工作流') }}</option>
        <option v-for="w in workflows" :key="w.id" :value="w.id">{{ tx('工作流：{0}', w.name) }}</option>
      </select>
      <button type="button" class="chip quiet" :disabled="disabled" @click="emit('edit')">{{ tx('编排') }}</button>
    </div>
  </div>
</template>

<style scoped>
.roster { display: grid; grid-template-columns: repeat(auto-fit, minmax(76px, 1fr)); }
.roster .chip { display: flex; flex-direction: column; align-items: center; gap: 4px; min-width: 0; padding: 8px 2px; border-radius: 14px; color: var(--mute); font-size: 13px; line-height: 1.35; text-align: center; overflow-wrap: anywhere; }
.roster .chip:hover { color: var(--fg); }
.roster .active { color: var(--fg); background: var(--soft); }
.foot { justify-content: center; gap: 6px 18px; margin-top: 8px; }
.flow { border: 0; background: none; max-width: 240px; }
@media (max-width: 720px) { .roster { grid-template-columns: repeat(auto-fill, minmax(72px, 1fr)); } }
</style>
