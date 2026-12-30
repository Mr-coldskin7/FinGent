<script setup lang="ts">
/** 登录与注册。登录之前看不到任何数据。 */
import { computed, onMounted, ref } from 'vue';
import { signIn, user, whoAmI } from '../utils/account';
import { getApiToken, setApiToken } from '../utils/api';
import { friendlyError } from '../utils/errors';
import { lang, tx } from '../utils/i18n';

const mode = ref<'login' | 'register'>('login');
const name = ref('');
const password = ref('');
const token = ref('');
const error = ref('');
const busy = ref(false);
const checking = ref(true);
/** 服务器另外设了访问令牌，要先填它才能登录 */
const needsToken = ref(false);

const title = computed(() => (mode.value === 'login' ? tx('登录') : tx('注册账号')));

function show(e: unknown) {
  if ((e as { code?: string }).code === 'unauthorized') needsToken.value = true;
  error.value = friendlyError(e);
}
async function check() {
  checking.value = true;
  error.value = '';
  try {
    await whoAmI();
  } catch (e) {
    show(e);
  } finally {
    checking.value = false;
  }
}
async function submit() {
  if (busy.value) return;
  busy.value = true;
  error.value = '';
  if (token.value.trim()) setApiToken(token.value);
  try {
    await signIn(mode.value, name.value.trim(), password.value);
  } catch (e) {
    show(e);
  } finally {
    busy.value = false;
  }
}
function swap() {
  mode.value = mode.value === 'login' ? 'register' : 'login';
  error.value = '';
}
onMounted(check);
</script>

<template>
  <main v-if="!user">
    <p v-if="checking" class="flex mute" role="status"><i class="dot run" />{{ tx('正在连接后端') }}</p>
    <form v-else @submit.prevent="submit">
      <div class="brand">FinGent</div>
      <h1>{{ title }}</h1>
      <p class="mute">{{ tx('持仓、消息、预警和历史对话都按账号分开保存。') }}</p>
      <label>{{ tx('用户名') }}<input v-model="name" class="field" autocomplete="username" maxlength="32" required autofocus /></label>
      <label>{{ tx('密码') }}<input v-model="password" class="field" type="password" :autocomplete="mode === 'login' ? 'current-password' : 'new-password'" :minlength="mode === 'register' ? 8 : undefined" maxlength="128" required /></label>
      <p v-if="mode === 'register'" class="small mute">{{ tx('密码至少 8 位。暂时不能找回密码，请记好。') }}</p>
      <label v-if="needsToken">{{ tx('服务器访问令牌') }}<input v-model="token" class="field" type="password" autocomplete="off" :placeholder="getApiToken() ? tx('已填写，重新输入可更换') : ''" /></label>
      <p v-if="error" class="fault" role="alert">{{ error }}</p>
      <button type="submit" class="btn main" :disabled="busy">{{ busy ? tx('请稍候') : title }}</button>
      <p class="flex">
        <button type="button" class="quiet" @click="swap">{{ mode === 'login' ? tx('没有账号，去注册') : tx('已有账号，去登录') }}</button>
        <button type="button" class="quiet push" @click="lang = lang === 'zh' ? 'en' : 'zh'">{{ lang === 'zh' ? 'English' : tx('中文') }}</button>
      </p>
    </form>
  </main>
</template>

<style scoped>
main { height: 100dvh; overflow: auto; display: grid; place-items: center; padding: 24px; }
form { width: 100%; max-width: 360px; display: flex; flex-direction: column; gap: 16px; }
.brand { font: 400 26px/1.2 var(--serif); }
label { display: flex; flex-direction: column; gap: 6px; font-size: 13px; color: var(--mute); }
label .field { font-size: 15px; color: var(--fg); }
</style>
