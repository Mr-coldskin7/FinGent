<script setup lang="ts">
/** 设置：.env 里的所有选项按组修改，另有访问令牌、语言和外观。角色在“Agent 编排”里管理。 */
import { tx } from '../../utils/i18n';
import { computed, onMounted, ref, watch } from 'vue';
import { GROUPS, type EnvField } from '../../utils/envFields';
import { friendlyError } from '../../utils/errors';
import { askPush, loadChannels } from '../../utils/push';
import { call } from '../../utils/studio';
import BrowserSettings from './BrowserSettings.vue';
import EnvForm from './EnvForm.vue';
import PushGuide from './PushGuide.vue';
import PushSettings from './PushSettings.vue';

const emit = defineEmits<{ studio: [] }>();
const LOCAL = 'local';

const fields = ref<EnvField[]>([]);
const pushPanel = ref<InstanceType<typeof PushSettings>>();
const presets = ref<Record<string, { base_url: string; model_name: string }>>({});
const roles = ref<string[]>([]);
const error = ref('');
const loading = ref(false);
const group = ref(askPush.value ? 'push' : 'model');
watch(askPush, (on) => {
  if (on) group.value = 'push';
  askPush.value = false;
}, { immediate: true });
/** 改过、但要重启后端才生效的项 */
const waiting = ref<string[]>([]);
const shown = computed(() => fields.value.filter((f) => f.group === group.value));

async function load() {
  loading.value = true;
  error.value = '';
  try {
    const data = await call<{ fields: EnvField[]; agents: string[]; presets: typeof presets.value }>('/settings');
    fields.value = data.fields;
    roles.value = data.agents;
    presets.value = data.presets;
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    loading.value = false;
  }
}
function saved(next: EnvField[], restart: string[]) {
  fields.value = next;
  void pushPanel.value?.refresh();
  void loadChannels();
  waiting.value = [...new Set([...waiting.value, ...restart])];
}
onMounted(load);
</script>

<template>
  <div class="settings">
    <nav :aria-label="tx('设置分组')">
      <button v-for="(g, id) in GROUPS" :key="id" type="button" :aria-current="group === id || undefined" @click="group = id"><i class="dot" />{{ tx(g.title) }}</button>
      <button type="button" :aria-current="group === LOCAL || undefined" @click="group = LOCAL"><i class="dot" />{{ tx('语言与外观') }}</button>
    </nav>
    <div class="view">
      <div class="pad">
        <p v-if="waiting.length" class="fault wait" role="status">{{ tx('有 {0} 项改动要重启后端才会生效。', waiting.length) }}</p>
        <BrowserSettings v-if="group === LOCAL" @studio="emit('studio')" />
        <template v-else>
          <h2>{{ tx(GROUPS[group]!.title) }}</h2>
          <p class="mute about">{{ tx(GROUPS[group]!.about) }}</p>
          <p v-if="error" class="fault" role="alert">{{ error }} <button type="button" class="quiet" @click="load">{{ tx('重试') }}</button></p>
          <p v-else-if="loading && !fields.length" class="mute"><i class="dot run" /> {{ tx('正在读取设置') }}</p>
          <PushGuide v-if="group === 'push'" />
          <EnvForm v-if="!error && (fields.length || !loading)" :key="group" :group="group" :fields="shown" :presets="presets" :roles="roles" @saved="saved" />
          <PushSettings v-if="group === 'push'" ref="pushPanel" @refresh="load" />
        </template>
      </div>
    </div>
  </div>
</template>

<style scoped>
.settings { flex: 1; min-height: 0; display: flex; }
nav { width: 190px; flex: none; overflow: auto; padding: 24px 0 24px 32px; display: flex; flex-direction: column; gap: 2px; }
nav button { display: flex; align-items: center; gap: 10px; flex: none; min-height: 38px; color: var(--mute); white-space: nowrap; }
nav button:hover, [aria-current] { color: var(--fg); }
nav .dot { width: 7px; height: 7px; border-color: var(--off); }
[aria-current] .dot { background: var(--fg); border-color: var(--fg); }
.pad { max-width: 620px; }
.about { margin: 6px 0 24px; }
.wait { margin-bottom: 24px; }
@media (max-width: 720px) {
  .settings { flex-direction: column; }
  nav { width: auto; flex-direction: row; gap: 20px; padding: 0 18px; }
}
</style>
