<script setup lang="ts">
/** 两种回测各自独立：一种在跑或卡住时，另一种照常可用，切换也不丢内容。 */
import { tx } from '../utils/i18n';
import { onMounted, reactive, ref } from 'vue';
import type { BacktestMode, BacktestOptions } from '../types/backtest';
import { friendlyError } from '../utils/errors';
import { call } from '../utils/studio';
import BacktestRun from './backtest/BacktestRun.vue';

const MODES: Record<BacktestMode, string> = { strategy: '代码策略', agent: 'Agent' };
const mode = ref<BacktestMode>('strategy');
const running = reactive<Record<BacktestMode, boolean>>({ strategy: false, agent: false });
const options = ref<BacktestOptions | null>(null);
const failed = ref('');

async function load() {
  failed.value = '';
  try {
    options.value = await call<BacktestOptions>('/backtest-options');
  } catch (e) {
    failed.value = friendlyError(e);
  }
}
onMounted(load);
</script>

<template>
  <div class="view">
    <div class="tabs" role="tablist" :aria-label="tx('回测模式')">
      <button v-for="(name, m) in MODES" :key="m" type="button" role="tab" class="mode-btn" :aria-selected="mode === m" @click="mode = m">
        <i class="dot" :class="{ run: running[m] }" />{{ tx(name) }}<span v-if="running[m]" class="small mute">{{ tx('回测中') }}</span>
      </button>
    </div>
    <p v-if="failed" class="fault load" role="alert">{{ tx('策略和角色列表加载失败：{0}', failed) }} <button type="button" class="quiet" @click="load">{{ tx('重试') }}</button></p>
    <BacktestRun v-for="(_, m) in MODES" v-show="mode === m" :key="m" v-model:running="running[m]" :mode="m" :options="options" :data-mode="m" @strategies="load" />
  </div>
</template>

<style scoped>
.tabs { padding: 0 32px; }
.tabs .dot.run { background: var(--blue-dot); border-color: var(--blue-dot); }
.load { margin: 12px 32px 0; }
@media (max-width: 720px) { .tabs { padding: 0 18px; } .load { margin: 12px 18px 0; } }
</style>
