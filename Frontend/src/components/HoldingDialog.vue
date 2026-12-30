<script setup lang="ts">
/** 添加或修改一只股票：先查到它，再按股数或金额填，最后决定要不要让 Agent 知道。 */
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from 'vue';
import { friendlyError } from '../utils/errors';
import { lookUp, money, readNumber, saveHolding, type Mine, type Stock } from '../utils/holdings';
import { tx } from '../utils/i18n';

const props = defineProps<{ row?: Mine }>();
const emit = defineEmits<{ saved: []; close: [] }>();

type Mode = 'shares' | 'amount' | 'watch';
const dialog = ref<HTMLDialogElement>();
const query = ref('');
const stock = ref<Stock | null>(null);
const looking = ref(false);
const lookError = ref('');
const mode = ref<Mode>(props.row && !props.row.shares ? 'watch' : 'shares');
const number = ref(props.row?.shares ? String(props.row.shares) : '');
const agentSees = ref(props.row?.agent_sees ?? false);
const error = ref('');
const saving = ref(false);
let timer: ReturnType<typeof setTimeout> | undefined;
let latest = 0;

const value = computed(() => readNumber(number.value));
/** 另一种写法是多少：填股数时显示市值，填金额时显示股数 */
const other = computed(() => {
  if (!stock.value || !value.value) return '';
  const { price, currency } = stock.value;
  return mode.value === 'shares'
    ? tx('按现价约 {0}', money(value.value * price, currency))
    : tx('按现价约 {0} 股', +(value.value / price).toFixed(4));
});
const ready = computed(() => !!stock.value && !looking.value && (mode.value === 'watch' || !!value.value));

async function find(text: string) {
  const mine = ++latest;
  looking.value = true;
  lookError.value = '';
  stock.value = null;
  try {
    const found = await lookUp(text);
    if (mine === latest) stock.value = found;
  } catch (e) {
    if (mine === latest) lookError.value = friendlyError(e);
  } finally {
    if (mine === latest) looking.value = false;
  }
}
watch(query, (text) => {
  clearTimeout(timer);
  latest++;
  stock.value = null;
  lookError.value = '';
  looking.value = !!text.trim();
  if (text.trim()) timer = setTimeout(() => void find(text.trim()), 400);
});
watch(mode, () => (number.value = ''));

async function save() {
  if (!ready.value || saving.value) return;
  saving.value = true;
  error.value = '';
  try {
    await saveHolding({
      query: stock.value!.symbol,
      ...(mode.value === 'watch' ? {} : { [mode.value]: value.value }),
      agent_sees: agentSees.value,
    });
    emit('saved');
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    saving.value = false;
  }
}

onMounted(async () => {
  dialog.value?.showModal();
  if (props.row) await find(props.row.symbol);
  await nextTick();
});
onUnmounted(() => {
  clearTimeout(timer);
  latest++;
});
</script>

<template>
  <dialog ref="dialog" :aria-label="row ? tx('修改持仓') : tx('添加股票')" @close="emit('close')" @click.self="dialog?.close()">
    <form @submit.prevent="save">
      <div class="flex"><h2>{{ row ? row.name : tx('添加股票') }}</h2><button type="button" class="quiet push" @click="dialog?.close()">{{ tx('取消') }}</button></div>

      <input v-if="!row" v-model="query" class="field" maxlength="60" autofocus autocomplete="off" :placeholder="tx('代码或名称，例如 NVDA、腾讯、600519')" :aria-label="tx('股票代码或名称')" />
      <p class="found" role="status">
        <span v-if="looking" class="flex mute"><i class="dot run" />{{ tx('正在查找') }}</span>
        <span v-else-if="lookError" class="fault">{{ lookError }}</span>
        <template v-else-if="stock"><b>{{ stock.name }}</b> <span class="mute">{{ tx('{0}，现价 {1}', stock.symbol, money(stock.price, stock.currency)) }}</span></template>
        <span v-else class="mute">{{ tx('输入后会自动查找，支持美股、港股和 A 股') }}</span>
      </p>

      <fieldset class="seg" :aria-label="tx('怎么填')">
        <label><input v-model="mode" type="radio" value="shares" />{{ tx('按股数') }}</label>
        <label><input v-model="mode" type="radio" value="amount" />{{ tx('按金额') }}</label>
        <label><input v-model="mode" type="radio" value="watch" />{{ tx('只关注') }}</label>
      </fieldset>
      <div v-if="mode !== 'watch'">
        <input v-model="number" class="field" inputmode="decimal" autocomplete="off" :placeholder="mode === 'shares' ? tx('持有多少股') : stock ? tx('持有多少钱，单位 {0}', tx(stock.currency)) : tx('持有多少钱')" :aria-label="mode === 'shares' ? tx('股数') : tx('金额')" />
        <p class="small mute">{{ number && value === undefined ? tx('要填大于 0 的数') : other || (mode === 'amount' ? tx('会按现价折成股数保存，之后市值跟着行情变') : ' ') }}</p>
      </div>

      <div>
        <label class="tick"><input v-model="agentSees" type="checkbox" />{{ tx('让 Agent 知道') }}</label>
        <p class="small mute">{{ agentSees ? tx('对话和会诊时，这只股票的股数和市值会写进提示词，发给你配置的模型服务。') : tx('只在本机计算风险，不会发给模型。') }}</p>
      </div>

      <p v-if="error" class="fault" role="alert">{{ error }}</p>
      <button type="submit" class="btn main" :disabled="!ready || saving">{{ saving ? tx('请稍候') : row ? tx('保存') : tx('添加') }}</button>
    </form>
  </dialog>
</template>

<style scoped>
dialog { width: min(460px, calc(100% - 32px)); max-height: 88dvh; margin: auto; overflow: auto; padding: 26px; border: 1px solid var(--line); border-radius: 18px; background: var(--bg); color: var(--fg); }
dialog::backdrop { background: rgba(0, 0, 0, 0.6); }
form { display: flex; flex-direction: column; gap: 16px; }
.field { width: 100%; }
.found { min-height: 26px; }
.found .fault { display: block; }
p.small { margin-top: 6px; }
</style>
