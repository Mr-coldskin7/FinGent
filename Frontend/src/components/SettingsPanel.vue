<script setup lang="ts">
/** 设置只放三件事：模型、访问令牌、外观。角色在“Agent 编排”里管理。 */
import { computed, onMounted, reactive, ref } from 'vue';
import { API_BASE, apiFetch, getApiToken, setApiToken } from '../utils/api';
import { friendlyError } from '../utils/errors';
import { call } from '../utils/studio';
import { theme } from '../utils/theme';

const emit = defineEmits<{ studio: [] }>();

interface Config { base_url: string; model_name: string; temperature: number }
interface Reply { success: boolean; message?: string; error?: string }
type Note = { ok: boolean; text: string } | null;

// ── 模型 ──
const CUSTOM = '';
const form = reactive<Config & { api_key: string }>({ api_key: '', base_url: '', model_name: '', temperature: 0.5 });
const saved = ref<Config | null>(null);
const presets = ref<Record<string, { base_url: string; model_name: string }>>({});
const busy = ref<'load' | 'test' | 'save' | 'reset' | ''>('');
const note = ref<Note>(null);
const confirming = ref(false);

/** 服务商由接口地址反推，不会和实际配置对不上 */
const preset = computed({
  get: () => Object.keys(presets.value).find((k) => presets.value[k]!.base_url === form.base_url) ?? CUSTOM,
  set: (name) => {
    const p = presets.value[name];
    if (p) Object.assign(form, p);
    else form.base_url = '';
  },
});
const moved = computed(() => !!saved.value && form.base_url !== saved.value.base_url);
const dirty = computed(() => !!form.api_key || !saved.value || (['base_url', 'model_name', 'temperature'] as const).some((k) => form[k] !== saved.value![k]));
const complete = computed(() => !!form.base_url.trim() && !!form.model_name.trim());

function adopt(c: Config) {
  saved.value = { base_url: c.base_url, model_name: c.model_name, temperature: c.temperature };
  Object.assign(form, saved.value, { api_key: '' });
}
async function attempt(kind: 'load' | 'test' | 'save' | 'reset', work: () => Promise<Note>) {
  busy.value = kind;
  note.value = null;
  try {
    note.value = await work();
  } catch (e) {
    note.value = { ok: false, text: friendlyError(e) };
  } finally {
    busy.value = '';
  }
}
const load = () =>
  attempt('load', async () => {
    const data = await call<Reply & { config: Config; presets?: typeof presets.value }>('/model/config');
    if (!data.success) throw new Error(data.error || '读取模型配置失败');
    presets.value = data.presets ?? {};
    adopt(data.config);
    return null;
  });
const test = () =>
  attempt('test', async () => {
    const { api_key, base_url, model_name } = form;
    const r = await call<Reply>('/model/test', 'POST', { api_key, base_url, model_name });
    return { ok: r.success, text: r.message || r.error || (r.success ? '连接正常' : '连接失败') };
  });
const save = () =>
  attempt('save', async () => {
    const { api_key, base_url, model_name, temperature } = form;
    const r = await call<Reply>('/model/config', 'PUT', {
      base_url, model_name, temperature, ...(api_key ? { api_key } : {}), ...(preset.value ? { preset: preset.value } : {}),
    });
    if (r.success) adopt(form);
    return { ok: r.success, text: r.message || r.error || (r.success ? '已保存，下一次提问生效' : '保存失败') };
  });
const reset = () =>
  attempt('reset', async () => {
    confirming.value = false;
    const r = await call<Reply & { config: Config }>('/model/reset', 'POST');
    if (!r.success) throw new Error(r.error || '恢复失败');
    adopt(r.config);
    return { ok: true, text: '已恢复为 .env 里的配置' };
  });
onMounted(load);

// ── 访问令牌：只存在本机浏览器 ──
const token = ref('');
const hasToken = ref(!!getApiToken());
const tokenNote = ref<Note>(null);
const checking = ref(false);

function saveToken() {
  setApiToken(token.value.trim());
  token.value = '';
  hasToken.value = true;
  void checkToken();
}
function clearToken() {
  setApiToken('');
  hasToken.value = false;
  tokenNote.value = { ok: true, text: '已从这台电脑清除' };
}
async function checkToken() {
  checking.value = true;
  tokenNote.value = null;
  try {
    // A protected endpoint: 200 means the token (or local access without one) is accepted.
    const res = await apiFetch(`${API_BASE}/api/v1/agents`);
    const data = res.ok ? null : await res.json().catch(() => ({}));
    tokenNote.value = res.ok ? { ok: true, text: '可以正常访问后端' } : { ok: false, text: data?.error || `后端拒绝访问（HTTP ${res.status}）` };
  } catch (e) {
    tokenNote.value = { ok: false, text: friendlyError(e) };
  } finally {
    checking.value = false;
  }
}
</script>

<template>
  <div class="view">
    <div class="pad settings">
      <section>
        <div class="about">
          <h2>模型</h2>
          <p class="mute">所有角色共用。接口需要兼容 OpenAI 格式。</p>
        </div>
        <form class="body" @submit.prevent="save">
          <p v-if="saved" class="flex"><i class="dot on" />正在使用 {{ saved.model_name }}</p>
          <label>服务商
            <select v-model="preset" class="field">
              <option v-for="(_, name) in presets" :key="name" :value="name">{{ name }}</option>
              <option :value="CUSTOM">自定义</option>
            </select>
          </label>
          <label>接口地址<input v-model="form.base_url" class="field" type="url" spellcheck="false" placeholder="https://api.openai.com/v1" /></label>
          <label>模型名称<input v-model="form.model_name" class="field" spellcheck="false" placeholder="例如 deepseek-chat" /></label>
          <label>API Key
            <input v-model="form.api_key" class="field" type="password" autocomplete="off" :placeholder="moved ? '换了服务商，请填它的 Key' : '留空则继续用现在的 Key'" />
          </label>
          <label>
            <span class="flex">温度<span class="num">{{ form.temperature.toFixed(2) }}</span><span class="push small mute">越低越稳定</span></span>
            <input v-model.number="form.temperature" type="range" min="0" max="1" step="0.05" />
          </label>
          <div class="flex">
            <button type="submit" class="btn main" :disabled="!!busy || !dirty || !complete || (moved && !form.api_key)">{{ busy === 'save' ? '保存中' : '保存' }}</button>
            <button type="button" class="btn" :disabled="!!busy || !complete || !form.api_key" @click="test">{{ busy === 'test' ? '测试中' : '测试连接' }}</button>
            <button v-if="!confirming" type="button" class="quiet push" :disabled="!!busy" @click="confirming = true">恢复默认</button>
            <span v-else class="flex push"><span class="mute">放弃网页上改过的配置？</span><button type="button" class="btn slim" @click="reset">恢复</button><button type="button" class="quiet" @click="confirming = false">取消</button></span>
          </div>
          <p v-if="!form.api_key" class="small mute">测试连接需要先填 API Key。</p>
          <p v-if="note" :class="note.ok ? 'mute' : 'fault'" role="status">{{ note.text }}</p>
        </form>
      </section>

      <section>
        <div class="about">
          <h2>访问令牌</h2>
          <p class="mute">只有后端设置了 FINGENT_API_TOKEN 才需要。令牌只存在这台电脑的浏览器里。</p>
        </div>
        <form class="body" @submit.prevent="saveToken">
          <p class="flex"><i class="dot" :class="hasToken ? 'on' : 'off'" />{{ hasToken ? '已保存令牌' : '没有保存令牌' }}</p>
          <label>令牌<input v-model="token" class="field" type="password" autocomplete="off" :placeholder="hasToken ? '输入新令牌会覆盖旧的' : '粘贴令牌'" /></label>
          <div class="flex">
            <button type="submit" class="btn main" :disabled="!token.trim()">保存</button>
            <button type="button" class="btn" :disabled="checking" @click="checkToken">{{ checking ? '检查中' : '检查能否访问' }}</button>
            <button v-if="hasToken" type="button" class="quiet push" @click="clearToken">清除</button>
          </div>
          <p v-if="tokenNote" :class="tokenNote.ok ? 'mute' : 'fault'" role="status">{{ tokenNote.text }}</p>
        </form>
      </section>

      <section>
        <div class="about"><h2>外观</h2></div>
        <fieldset class="seg body" aria-label="主题">
          <label><input v-model="theme" type="radio" value="dark" />黑色</label>
          <label><input v-model="theme" type="radio" value="light" />白色</label>
        </fieldset>
      </section>

      <p class="mute">想改角色的名字、头像或分析方式？去 <button type="button" class="quiet" @click="emit('studio')">Agent 编排</button></p>
    </div>
  </div>
</template>

<style scoped>
section { display: grid; grid-template-columns: 260px minmax(0, 460px); gap: 20px 56px; padding: 4px 0 40px; margin-bottom: 36px; border-bottom: 1px solid var(--line); }
.about h2 { margin-bottom: 6px; }
.body { display: flex; flex-direction: column; gap: 16px; align-content: start; }
fieldset.body { flex-direction: row; align-items: center; }
form label { display: flex; flex-direction: column; gap: 6px; }
form input, form select { width: 100%; }
@media (max-width: 900px) { section { grid-template-columns: minmax(0, 1fr); } }
</style>
