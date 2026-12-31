/** 官网的风险指挥中心：一次真实巡检的记录加模拟案例。筛选和人工结论只在页面里，不连后端。 */
import { reactive } from 'vue';
import type { Found } from '../components/risk/FinancialsPanel.vue';
import type { Checks } from '../components/risk/PaymentPanel.vue';
import type { Alert, AlertDetail, AlertSource, Team } from '../utils/risk';
import recording from './overview-demo.json';

export const recordedAt = recording.recorded_at;
export const payments = recording.payments as Checks;
export const financials = recording.financials as unknown as Found;
const details = reactive(recording.details as unknown as Record<string, AlertDetail & { team: Team }>);

export const recorded: AlertSource = {
  async list({ category, risk_level, status }) {
    const all = recording.order.map((id) => details[id]!.alert);
    const alerts = all
      .filter((a) => (!category || a.category === category) && (!risk_level || a.risk_level === risk_level) && (!status || (status === 'handled' ? a.status !== 'pending' : a.status === status)))
      .sort((a, b) => Number(a.status !== 'pending') - Number(b.status !== 'pending'));
    const pending = all.filter((a) => !a.is_simulated && a.status === 'pending').length;
    return { alerts, categories: recording.categories, counts: { pending, simulated: recording.counts.simulated } };
  },
  detail: async (id) => details[id]!,
  team: async (id) => details[id]!.team,
  async decide(id, d) {
    const found = details[id]!;
    const at = new Date().toISOString();
    const decision = found.alert.is_simulated ? d.decision ?? 'dismissed' : null;
    const alert: Alert = {
      ...found.alert,
      status: d.action === 'confirm' ? 'confirmed' : 'ignored',
      resolution: { resolved_at: at, note: d.note, decision },
      human_confirm_items: found.alert.human_confirm_items.map((i) => ({ ...i, checked: d.checked.includes(i.id) })),
    };
    const flow = found.flow.map((s) => (s.step === '人工确认' ? { ...s, state: 'done' as const, text: '你在这个页面做了结论', at } : s));
    details[id] = { ...found, alert, flow };
  },
};
