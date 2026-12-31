/** 角色与工作流的共享状态：聊天页和编排页看到的是同一份。 */
import { ref, watch } from 'vue';
import { API_BASE, apiFetch } from './api';
import { httpError } from './errors';
import { tx } from './i18n';
import { setAgentProfiles } from './agents';
import type { Edge, FlowNode, Mode, Workflow } from './workflow';

export interface AgentInfo {
  name: string;
  description: string;
  allowed_tools: string[];
  custom?: boolean;
  default_vote?: boolean;
  display_name?: string;
  color?: string;
  avatar?: string;
}
export interface Profile {
  display_name: string;
  color: string;
  avatar: string;
}
export interface AgentSpec extends Profile {
  description: string;
  instructions: string;
  tools: string[];
  default_vote: boolean;
  /** 附带的文字资料：相对路径 → 内容 */
  files: Record<string, string>;
}

export const agents = ref<AgentInfo[]>([]);
export const workflows = ref<Workflow[]>([]);
/** 别的页面要求在编排页打开的图：已存的给 id，否则是一份还没保存的草稿 */
export const wanted = ref<{ id: string } | { name: string; nodes: FlowNode[]; edges: Edge[]; mode: Mode } | null>(null);

/** 风险指挥中心会诊用的工作流。null 是还没选过，'' 是选了默认链路 */
export const riskFlow = ref(localStorage.getItem('fingent.riskFlow'));
watch(riskFlow, (v) => { if (v !== null) localStorage.setItem('fingent.riskFlow', v); });

/** 发送请求并取出 JSON；失败时抛出后端给的中文原因。 */
export async function call<T = Record<string, unknown>>(path: string, method = 'GET', body?: unknown): Promise<T> {
  const res = await apiFetch(`${API_BASE}/api/v1${path}`, {
    method,
    ...(body === undefined
      ? {}
      : { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),
  });
  const data = await res.json().catch(() => null);
  if (!res.ok || !data) {
    const detail = data?.detail;
    const text = Array.isArray(detail)
      ? detail.map((d: { msg?: string }) => (d.msg ?? '').replace(/^Value error, /, '')).join(tx('；'))
      : (detail ?? data?.error);
    throw Object.assign(httpError(res.status, text), { code: data?.code });
  }
  return data as T;
}

export async function loadAgents(): Promise<void> {
  try {
    agents.value = (await call<{ agents?: AgentInfo[] }>('/agents')).agents ?? [];
  } catch (e) {
    agents.value = [];
    throw e;
  }
  setAgentProfiles(agents.value);
}

export async function loadWorkflows(): Promise<void> {
  workflows.value = (await call<{ workflows?: Workflow[] }>('/studio/workflows')).workflows ?? [];
}
