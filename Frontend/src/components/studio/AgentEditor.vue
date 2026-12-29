<script setup lang="ts">
/** 新建或编辑一个角色。内置角色只能改名称、颜色和头像，可复制成新角色再改。 */
import { computed, onMounted, ref } from 'vue';
import { agentColor, agentLabel } from '../../utils/agents';
import { call, type AgentSpec } from '../../utils/studio';
import { friendlyError } from '../../utils/errors';
import { GAZES, SHAPES, botValue, defaultBot, parseBot } from '../../utils/bot';
import { shrinkImage } from '../../utils/image';
import AgentAvatar from './AgentAvatar.vue';

const props = defineProps<{ name: string | null }>();
const emit = defineEmits<{ saved: [name: string]; deleted: [name: string]; close: [] }>();

const blank = (): AgentSpec => ({
  display_name: '', color: '#60a5fa', avatar: defaultBot(String(Math.random())), description: '', tools: [], default_vote: false,
  instructions: '## 身份\n你是……\n\n## 分析步骤\n1. 先用工具取得真实数据\n2. ……\n\n## 判断标准\n- 什么情况看多：\n- 什么情况看空：',
});

const id = ref(props.name);
const custom = ref(true);
const form = ref<AgentSpec>(blank());
const tools = ref<{ name: string; description: string }[]>([]);
const busy = ref(true);
const error = ref('');
const confirming = ref(false);
const file = ref<HTMLInputElement>();
const look = computed(() => parseBot(form.value.avatar));
const gaze = computed(() => look.value?.gaze ?? 0);
const full = computed(() => custom.value || !id.value);

async function attempt(work: () => Promise<void>) {
  busy.value = true;
  error.value = '';
  try {
    await work();
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    busy.value = false;
  }
}

onMounted(() =>
  attempt(async () => {
    tools.value = (await call<{ tools: typeof tools.value }>('/studio/tools')).tools;
    if (!props.name) return;
    const { agent } = await call<{ agent: AgentSpec & { custom: boolean } }>(`/studio/agents/${props.name}`);
    custom.value = agent.custom;
    form.value = {
      display_name: agent.display_name || agentLabel(props.name),
      color: agent.color || agentColor(props.name),
      avatar: agent.avatar || defaultBot(props.name),
      description: agent.description,
      instructions: agent.instructions,
      tools: agent.tools,
      default_vote: agent.default_vote,
    };
  }),
);

const save = () =>
  attempt(async () => {
    const path = `/studio/agents${id.value ? `/${id.value}` : ''}${full.value ? '' : '/profile'}`;
    const { name } = await call<{ name: string }>(path, id.value ? 'PUT' : 'POST', form.value);
    emit('saved', name);
  });

const remove = () =>
  attempt(async () => {
    await call(`/studio/agents/${id.value}`, 'DELETE');
    emit('deleted', id.value!);
  });

function duplicate() {
  id.value = null;
  custom.value = true;
  form.value = {
    ...form.value,
    display_name: `${form.value.display_name}副本`.slice(0, 20),
    description: form.value.description.slice(0, 300),
    default_vote: false,
  };
}

const upload = (e: Event) =>
  attempt(async () => {
    const input = e.target as HTMLInputElement;
    const picked = input.files?.[0];
    input.value = '';
    if (picked) form.value.avatar = await shrinkImage(picked);
  });
</script>

<template>
  <form class="editor" aria-label="编辑角色" @submit.prevent="save">
    <div class="head">
      <AgentAvatar :avatar="form.avatar" :color="form.color" :size="64" />
      <strong>{{ id ? form.display_name : '新建角色' }}</strong>
      <button type="button" class="plain" aria-label="关闭" @click="emit('close')">×</button>
    </div>

    <label>名称<input v-model="form.display_name" maxlength="20" required /></label>

    <fieldset>
      <legend>头像</legend>
      <div class="bots">
        <button
          v-for="(s, i) in SHAPES"
          :key="s.name"
          type="button"
          class="plain"
          :class="{ on: look?.shape === i }"
          :aria-label="`使用头像：${s.name}`"
          :title="s.name"
          @click="form.avatar = botValue({ shape: i, gaze })"
        ><AgentAvatar :avatar="botValue({ shape: i, gaze })" :color="form.color" :size="38" /></button>
      </div>
      <div class="row">
        <button type="button" @click="file?.click()">上传图片</button>
        <button v-if="look" type="button" @click="form.avatar = botValue({ ...look, gaze: (gaze + 1) % GAZES.length })">换个神态</button>
        <label class="inline">颜色<input v-model="form.color" type="color" /></label>
        <input ref="file" type="file" hidden accept="image/png,image/jpeg,image/webp" @change="upload" />
      </div>
    </fieldset>

    <template v-if="full">
      <label>一句话说明<input v-model="form.description" maxlength="300" required placeholder="擅长什么，什么时候该用" /></label>
      <label>工作方式<textarea v-model="form.instructions" rows="11" maxlength="20000" required /></label>
      <p class="hint">投票格式会自动加上，不用写。</p>
      <fieldset>
        <legend>可用工具（{{ form.tools.length ? `已选 ${form.tools.length} 个` : '不选 = 全部可用' }}）</legend>
        <div class="tools">
          <label v-for="t in tools" :key="t.name" class="inline" :title="t.description">
            <input v-model="form.tools" type="checkbox" :value="t.name" />{{ t.name }}
          </label>
        </div>
      </fieldset>
      <label class="inline"><input v-model="form.default_vote" type="checkbox" />自动模式也可以选用</label>
    </template>
    <p v-else class="hint">内置角色只能改名称、颜色和头像。想改分析方式，可以复制成新角色。</p>

    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <div class="row">
      <button type="submit" class="primary" :disabled="busy">保存</button>
      <button v-if="id" type="button" :disabled="busy" @click="duplicate">复制成新角色</button>
      <button v-if="id && custom && !confirming" type="button" :disabled="busy" @click="confirming = true">删除</button>
      <button v-if="confirming" type="button" class="danger" :disabled="busy" @click="remove">确认删除</button>
    </div>
  </form>
</template>

<style scoped>
.editor { display: flex; flex-direction: column; gap: 0.85rem; padding: 1rem; font-size: 0.84rem; }
.head, .row { display: flex; align-items: center; gap: 0.6rem; flex-wrap: wrap; }
.head strong { flex: 1; font-size: 1rem; }
label { display: flex; flex-direction: column; gap: 0.3rem; color: rgba(255, 255, 255, 0.65); }
.inline { flex-direction: row; align-items: center; }
fieldset { border: 0; display: flex; flex-direction: column; gap: 0.5rem; min-width: 0; }
legend { color: rgba(255, 255, 255, 0.65); margin-bottom: 0.3rem; }
.bots { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 0.1rem; }
.bots button.plain { padding: 0.2rem; border-radius: 10px; justify-self: center; line-height: 0; }
.bots .on { box-shadow: 0 0 0 1.5px rgba(255, 255, 255, 0.55); }
.tools { max-height: 170px; overflow: auto; display: grid; gap: 0.35rem; }
input:not([type='checkbox'], [type='color']), textarea {
  width: 100%; padding: 0.45rem 0.6rem; border: 1px solid rgba(255, 255, 255, 0.15); border-radius: 7px;
  background: #121214; color: #e4e4e7; font: inherit; line-height: 1.55; resize: vertical;
}
input[type='color'] { width: 34px; height: 26px; border: 0; background: none; }
.hint { color: rgba(255, 255, 255, 0.45); font-size: 0.77rem; }
.error { color: #f87171; }
</style>
