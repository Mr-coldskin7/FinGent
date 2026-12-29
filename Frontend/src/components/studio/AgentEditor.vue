<script setup lang="ts">
/** 新建或编辑一个角色。内置角色在这里改名称和头像；想改分析方式，复制成新角色，或直接改它的 SKILL.md。 */
import { tx } from '../../utils/i18n';
import { computed, onMounted, ref } from 'vue';
import { agentColor, agentLabel } from '../../utils/agents';
import { call, type AgentSpec } from '../../utils/studio';
import { friendlyError } from '../../utils/errors';
import { GAZES, SHAPES, botValue, defaultBot, parseBot } from '../../utils/bot';
import { shrinkImage } from '../../utils/image';
import AgentAvatar from './AgentAvatar.vue';
import SkillFile from './SkillFile.vue';

const props = defineProps<{ name: string | null }>();
const emit = defineEmits<{ saved: [name: string]; deleted: [name: string]; close: [] }>();

const blank = (): AgentSpec => ({
  display_name: '', color: '#60a5fa', avatar: defaultBot(String(Math.random())), description: '', tools: [], default_vote: false,
  instructions: tx('## 身份\n你是……\n\n## 分析步骤\n1. 先用工具取得真实数据\n2. ……\n\n## 判断标准\n- 什么情况看多：\n- 什么情况看空：'),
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
    display_name: tx('{0}副本', form.value.display_name).slice(0, 20),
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
  <form class="editor" :aria-label="tx('编辑角色')" @submit.prevent="save">
    <div class="head">
      <AgentAvatar :avatar="form.avatar" :size="96" follow />
      <h2>{{ id ? form.display_name : tx('新建角色') }}</h2>
      <button type="button" class="icon-btn" :aria-label="tx('关闭')" @click="emit('close')"><svg class="glyph" viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18" /></svg></button>
    </div>

    <label>{{ tx('名称') }}<input v-model="form.display_name" class="field" maxlength="20" required /></label>

    <fieldset>
      <legend>{{ tx('头像') }}</legend>
      <div class="bots">
        <button
          v-for="(s, i) in SHAPES" :key="s.name" type="button" :class="{ on: look?.shape === i }"
          :aria-label="tx('使用头像：{0}', s.name)" :title="s.name" @click="form.avatar = botValue({ shape: i, gaze })"
        ><AgentAvatar :avatar="botValue({ shape: i, gaze })" :size="48" /></button>
      </div>
      <div class="flex">
        <button v-if="look" type="button" class="btn slim" @click="form.avatar = botValue({ ...look, gaze: (gaze + 1) % GAZES.length })">{{ tx('换个神态') }}</button>
        <button type="button" class="btn slim" @click="file?.click()">{{ tx('上传图片') }}</button>
        <input ref="file" type="file" hidden accept="image/png,image/jpeg,image/webp" @change="upload" />
      </div>
    </fieldset>

    <template v-if="full">
      <label>{{ tx('一句话说明') }}<input v-model="form.description" class="field" maxlength="300" required :placeholder="tx('擅长什么，什么时候该用')" /></label>
      <label>{{ tx('工作方式') }}<textarea v-model="form.instructions" class="field" rows="11" maxlength="20000" required /></label>
      <p class="small mute">{{ tx('投票格式会自动加上，不用写。') }}</p>
      <fieldset>
        <legend>{{ tx('可用工具，{0}', form.tools.length ? tx('已选 {0} 个', form.tools.length) : tx('不选表示全部可用')) }}</legend>
        <div class="tools">
          <label v-for="t in tools" :key="t.name" class="tick" :title="t.description"><input v-model="form.tools" type="checkbox" :value="t.name" />{{ t.name }}</label>
        </div>
      </fieldset>
      <label class="tick"><input v-model="form.default_vote" type="checkbox" />{{ tx('自动模式也可以选用') }}</label>
    </template>
    <p v-else class="small mute">{{ tx('这是内置角色。想要不同的分析方式，建议复制成新角色再改。') }}</p>

    <p v-if="error" class="fault" role="alert">{{ error }}</p>
    <div class="flex">
      <button type="submit" class="btn main" :disabled="busy">{{ tx('保存') }}</button>
      <button v-if="id" type="button" class="btn" :disabled="busy" @click="duplicate">{{ tx('复制成新角色') }}</button>
      <button v-if="id && custom && !confirming" type="button" class="quiet push" :disabled="busy" @click="confirming = true">{{ tx('删除') }}</button>
      <button v-if="confirming" type="button" class="btn push" :disabled="busy" @click="remove">{{ tx('确认删除') }}</button>
    </div>
    <SkillFile v-if="id && !custom" :name="id" />
  </form>
</template>

<style scoped>
.editor { display: flex; flex-direction: column; gap: 18px; padding: 18px 20px 40px; }
.head { display: flex; align-items: center; gap: 12px; }
.head h2 { flex: 1; min-width: 0; font-size: 24px; }
.head .icon-btn { align-self: flex-start; }
.editor > label:not(.tick) { display: flex; flex-direction: column; gap: 6px; }
.field { width: 100%; }
fieldset { border: 0; display: flex; flex-direction: column; gap: 10px; min-width: 0; }
legend { margin-bottom: 6px; }
.bots { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 4px; }
.bots button { padding: 2px; border-radius: 12px; justify-self: center; line-height: 0; }
.bots button:hover, .bots .on { background: var(--soft); }
.bots .on { box-shadow: 0 0 0 1.5px var(--fg); }
.tools { max-height: 190px; overflow: auto; font-size: 13px; }
.tools .tick { padding: 3px 0; overflow-wrap: anywhere; }
</style>
