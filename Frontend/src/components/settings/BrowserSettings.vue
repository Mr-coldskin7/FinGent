<script setup lang="ts">
/** 只存在这个浏览器里的设置：语言、外观、访问后端用的令牌。 */
import { tx } from '../../utils/i18n';
import { ref } from 'vue';
import { API_BASE, apiFetch, getApiToken, setApiToken } from '../../utils/api';
import { friendlyError, httpError } from '../../utils/errors';
import { lang } from '../../utils/i18n';
import { PRICE_COLORS, priceColors, theme, type PriceColors } from '../../utils/theme';

const emit = defineEmits<{ studio: [] }>();

const COLORS: Record<PriceColors, [string, string]> = {
  blue: ['蓝涨灰跌', '默认'],
  'green-up': ['绿涨红跌', '美股、港股习惯'],
  'red-up': ['红涨绿跌', 'A 股习惯'],
};

const token = ref('');
const hasToken = ref(!!getApiToken());
const note = ref<{ ok: boolean; text: string } | null>(null);
const checking = ref(false);

function saveToken() {
  setApiToken(token.value.trim());
  token.value = '';
  hasToken.value = true;
  void check();
}
function clearToken() {
  setApiToken('');
  hasToken.value = false;
  note.value = { ok: true, text: tx('已从这台电脑清除') };
}
async function check() {
  checking.value = true;
  note.value = null;
  try {
    // A protected endpoint: 200 means the token (or local access without one) is accepted.
    const res = await apiFetch(`${API_BASE}/api/v1/agents`);
    if (!res.ok) throw httpError(res.status, (await res.json().catch(() => null))?.error);
    note.value = { ok: true, text: tx('可以正常访问后端') };
  } catch (e) {
    note.value = { ok: false, text: friendlyError(e) };
  } finally {
    checking.value = false;
  }
}
</script>

<template>
  <section>
    <h2>{{ tx('语言与外观') }}</h2>
    <p class="mute">{{ tx('语言同时决定角色用什么语言回答。这一页的设置只存在这个浏览器里。') }}</p>
    <fieldset class="seg" :aria-label="tx('语言')">
      <label><input v-model="lang" type="radio" value="zh" />{{ tx('中文') }}</label>
      <label><input v-model="lang" type="radio" value="en" />English</label>
    </fieldset>
    <fieldset class="seg" :aria-label="tx('主题')">
      <label><input v-model="theme" type="radio" value="dark" />{{ tx('黑色') }}</label>
      <label><input v-model="theme" type="radio" value="light" />{{ tx('白色') }}</label>
    </fieldset>
  </section>
  <section>
    <h2>{{ tx('涨跌颜色') }}</h2>
    <p class="mute">{{ tx('用在行情、持仓、回测收益和 K 线上。') }}</p>
    <fieldset class="seg prices" :aria-label="tx('涨跌颜色')">
      <label v-for="c in PRICE_COLORS" :key="c" :data-prices="c">
        <input v-model="priceColors" type="radio" :value="c" />
        <span class="name">{{ tx(COLORS[c][0]) }} <span class="small mute">{{ tx(COLORS[c][1]) }}</span></span>
        <span class="num move up">+1.25%</span><span class="num move down">−1.25%</span>
      </label>
    </fieldset>
  </section>
  <section>
    <h2>{{ tx('这个浏览器的访问令牌') }}</h2>
    <p class="mute">{{ tx('后端设置了访问令牌时才需要，从其他设备打开页面时在这里填写。') }}</p>
    <form @submit.prevent="saveToken">
      <p class="flex"><i class="dot" :class="hasToken ? 'on' : 'off'" />{{ hasToken ? tx('已保存令牌') : tx('没有保存令牌') }}</p>
      <input v-model="token" class="field" type="password" autocomplete="off" :aria-label="tx('令牌')" :placeholder="hasToken ? tx('输入新令牌会覆盖旧的') : tx('粘贴令牌')" />
      <div class="flex">
        <button type="submit" class="btn main" :disabled="!token.trim()">{{ tx('保存') }}</button>
        <button type="button" class="btn" :disabled="checking" @click="check">{{ checking ? tx('检查中') : tx('检查能否访问') }}</button>
        <button v-if="hasToken" type="button" class="quiet push" @click="clearToken">{{ tx('清除') }}</button>
      </div>
      <p v-if="note" :class="note.ok ? 'mute' : 'fault'" role="status">{{ note.text }}</p>
    </form>
  </section>
  <p class="mute">{{ tx('想改角色的名字、头像或分析方式？去') }} <button type="button" class="quiet" @click="emit('studio')">{{ tx('Agent 编排') }}</button></p>
</template>

<style scoped>
section { display: flex; flex-direction: column; gap: 16px; margin-bottom: 44px; }
.prices { flex-direction: column; }
.prices .name { width: 220px; }
form { display: flex; flex-direction: column; gap: 16px; }
</style>
