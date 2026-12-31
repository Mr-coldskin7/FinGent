/** 官网的风险指挥中心：一次真实巡检的记录加模拟案例。筛选和人工结论只在页面里，不连后端。 */
import { reactive } from 'vue';
import { agentLabel } from '../utils/agents';
import type { Found } from '../components/risk/FinancialsPanel.vue';
import type { Checks } from '../components/risk/PaymentPanel.vue';
import type { AmlRecommendation, Alert, AlertDetail, AlertSource, Team } from '../utils/risk';
import { VOTE, consult } from './consult';
import { deskOf } from './live/case';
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
  async consult(id, tell, signal) {
    const found = details[id]!;
    const { alert, team } = found;
    const before = found.note;
    let done;
    try {
      done = await consult(alert, team, tell, (note) => (found.note = note), signal);
    } catch (e) {
      found.note = before;
      throw e;
    }
    const at = new Date().toISOString();
    const said = team.roles.map((agent) => ({ agent, agent_label: agentLabel(agent), ...done.roles[agent]!, vote: VOTE[done.roles[agent]!.call!]! }));
    const bank = deskOf(alert) === 'bank';
    const count = (v: string) => said.filter((s) => s.vote === v).length;
    // As Risk/aml.py: two votes report, only all together dismiss.
    const verdict: AmlRecommendation = count('建议上报') >= 2 ? '建议上报' : count('建议排除') === said.length ? '建议排除' : '补充资料';
    found.alert = {
      ...alert,
      consulted: true,
      materials: team.materials,
      workflow: bank ? null : { nodes: team.roles, edges: team.edges },
      consultation_steps: said.map((s) => ({ timestamp: at, agent: s.agent, agent_label: s.agent_label, step_type: 'finding', title: `提交结论：${s.vote}`, detail: s.text })),
      ...(bank
        ? { aml_panel: { recommendation: verdict, summary: done.chair, reasons: [], missing: [], opinions: said.map((s) => ({ agent: s.agent, agent_label: s.agent_label, recommendation: s.vote as AmlRecommendation, summary: s.text, reasons: [], rejected_tx_ids: [], error: '' })) } }
        : { impact_analysis: done.chair, agent_votes: said.map((s) => ({ agent: s.agent, agent_label: s.agent_label, vote: s.vote, summary: s.text })) }),
    };
    found.flow = found.flow.map((s) => (s.step === '会诊' ? { ...s, state: 'done' as const, text: `${said.length} 个角色完成`, at } : s));
    tell({ type: 'result', alert_id: id });
  },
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
