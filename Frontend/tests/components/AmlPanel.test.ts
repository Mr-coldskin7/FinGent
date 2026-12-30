import { flushPromises, mount } from '@vue/test-utils';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { lang } from '../../src/utils/i18n';

const mockApiFetch = vi.fn();

vi.mock('../../src/utils/api', () => ({
  API_BASE: 'http://localhost:8000',
  apiFetch: (...args: unknown[]) => mockApiFetch(...args),
}));

import AmlPanel from '../../src/components/risk/AmlPanel.vue';

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

const demoCases = [
  {
    case_id: 'aml_20260415_SIM-HK-8801_structuring',
    rule_code: 'structuring',
    rule_label: '拆分转账',
    risk_level: 'HIGH',
    account_id: 'SIM-HK-8801',
    account_name: '模拟账户·港岛跨境贸易样本 A',
    title: '【拆分转账预警】SIM-HK-8801 在 7.2 小时内连续 4 笔贴槛转出',
    summary: '24 小时内 4 笔单笔位于 $5,000-$10,000 的转出，累计 $36,600.00。',
    total_amount_usd: 36600,
    detected_at: '2026-04-15T17:00:00+08:00',
    occurred_at: '2026-04-15T16:30:00+08:00',
    matched_tx_ids: ['SIM-TX-1003', 'SIM-TX-1004'],
    matched_transactions: [
      {
        tx_id: 'SIM-TX-1003',
        account_id: 'SIM-HK-8801',
        account_name: '模拟账户·港岛跨境贸易样本 A',
        counterparty: 'SIM-CP-SPLIT-01',
        direction: 'out',
        amount_usd: 9200,
        currency: 'USD',
        timestamp: '2026-04-15T09:15:00+08:00',
        channel: 'SWIFT',
        memo: '模拟咨询服务拆分款-1',
        is_simulated: true,
      },
    ],
    requires_human_review: true,
    human_confirm_items: [
      { id: 'hc_s1', reason_type: 'high_risk', text: '核对账户 KYC 与对手方关联关系', checked: false },
      { id: 'hc_s2', reason_type: 'missing_data', text: '查验贸易合同与发票凭证', checked: false },
    ],
    action_recommendations: ['补充贸易单据并由合规官人工复核'],
    is_simulated: true,
    review_status: 'pending',
    review_record: null,
  },
  {
    case_id: 'aml_20260415_SIM-HK-8802_rapid_pass_through',
    rule_code: 'rapid_pass_through',
    rule_label: '快进快出',
    risk_level: 'HIGH',
    account_id: 'SIM-HK-8802',
    account_name: '模拟账户·九龙离岸结算样本 B',
    title: '【快进快出预警】SIM-HK-8802 大额入账后 73 分钟内转出 93.3%',
    summary: '收到 $120,000 后 73 分钟内转出 $112,000。',
    total_amount_usd: 112000,
    detected_at: '2026-04-15T17:00:00+08:00',
    occurred_at: '2026-04-15T11:18:00+08:00',
    matched_tx_ids: ['SIM-TX-2002', 'SIM-TX-2003'],
    matched_transactions: [],
    requires_human_review: true,
    human_confirm_items: [{ id: 'hc_r1', reason_type: 'high_risk', text: '核验上游资金来源', checked: false }],
    action_recommendations: ['排查资金过桥链路'],
    is_simulated: true,
    review_status: 'pending',
    review_record: null,
  },
  {
    case_id: 'aml_20260415_SIM-HK-8803_late_night_large',
    rule_code: 'late_night_large',
    rule_label: '深夜大额',
    risk_level: 'HIGH',
    account_id: 'SIM-HK-8803',
    account_name: '模拟账户·中环私人财富样本 C',
    title: '【深夜大额预警】SIM-HK-8803 于 02:18（+08:00）异常大额转出 $88,000',
    summary: '深夜转出 $88,000，为日间均值 5.9 倍。',
    total_amount_usd: 88000,
    detected_at: '2026-04-15T17:00:00+08:00',
    occurred_at: '2026-04-15T02:18:00+08:00',
    matched_tx_ids: ['SIM-TX-3004'],
    matched_transactions: [],
    requires_human_review: true,
    human_confirm_items: [{ id: 'hc_n1', reason_type: 'high_risk', text: '回访核实是否本人授权', checked: false }],
    action_recommendations: ['核验登录设备与授权日志'],
    is_simulated: true,
    review_status: 'pending',
    review_record: null,
  },
];

const demoEvents = demoCases.map((c) => ({
  event_id: `evt_20260415_${c.account_id}_${c.rule_code}`,
  event_type: 'suspicious_transaction',
  symbol: null,
  related_symbols: [],
  occurred_at: c.occurred_at,
  detected_at: c.detected_at,
  title: c.title,
  summary: c.summary,
  source_name: '银行反洗钱规则引擎（模拟数据）',
  source_url: '',
  raw_data: {
    is_simulated: true,
    region: 'HK',
    case_id: c.case_id,
    rule_code: c.rule_code,
    rule_label: c.rule_label,
    account_id: c.account_id,
    total_amount_usd: c.total_amount_usd,
    matched_tx_ids: c.matched_tx_ids,
    requires_human_review: true,
    human_confirm_items: c.human_confirm_items,
    triggers: [`aml_${c.rule_code}`],
  },
}));

const demoResponse = () => ({
  success: true,
  is_simulated: true,
  disclaimer: '以下全部为模拟账户交易流水，仅用于银行反洗钱（AML）可疑交易监测与人工复核流程演示，不含任何真实客户信息。',
  rules: [
    { rule_code: 'structuring', rule_label: '拆分转账', description: '24 小时内多笔贴槛转出', thresholds: {} },
    { rule_code: 'rapid_pass_through', rule_label: '快进快出', description: '大额入账后 120 分钟内高比例转出', thresholds: {} },
    { rule_code: 'late_night_large', rule_label: '深夜大额', description: '00:00-05:00 异常大额转出', thresholds: {} },
  ],
  summary: {
    total_transactions: 1,
    total_accounts: 4,
    total_cases: 3,
    high_risk_cases: 3,
    medium_risk_cases: 0,
    pending_review_cases: 3,
    reviewed_cases: 0,
    by_rule: { structuring: 1, rapid_pass_through: 1, late_night_large: 1 },
    by_status: { pending: 3, confirmed_suspicious: 0, escalated: 0, dismissed: 0 },
  },
  transactions: demoCases[0]!.matched_transactions,
  cases: structuredClone(demoCases),
  events: structuredClone(demoEvents),
});

beforeEach(() => {
  mockApiFetch.mockReset();
  mockApiFetch.mockImplementation(async (url: string, init?: RequestInit) => {
    if (url.endsWith('/api/v1/aml/demo')) {
      return json(demoResponse());
    }
    if (url.includes('/api/v1/aml/cases/') && url.endsWith('/review')) {
      const payload = JSON.parse(String(init?.body ?? '{}'));
      const updated = {
        ...structuredClone(demoCases[0]!),
        review_status: payload.action,
        human_confirm_items: demoCases[0]!.human_confirm_items.map((item) => ({
          ...item,
          checked: (payload.checked_item_ids as string[]).includes(item.id),
        })),
        review_record: {
          case_id: demoCases[0]!.case_id,
          action: payload.action,
          checked_item_ids: payload.checked_item_ids,
          operator: payload.operator,
          note: payload.note,
          reviewed_at: '2026-04-15T18:10:00+08:00',
        },
      };
      return json({
        success: true,
        is_simulated: true,
        case: updated,
        event: demoEvents[0],
      });
    }
    return json({ detail: 'Not Found' }, 404);
  });
});

afterEach(() => {
  lang.value = 'zh';
});

it('顶部显著展示「模拟数据」免责声明，每张案例卡片均带「模拟数据」徽章，且支持规则筛选', async () => {
  const w = mount(AmlPanel);
  await flushPromises();

  const banner = w.get('[data-testid="aml-disclaimer"]');
  expect(banner.text()).toContain(
    '模拟数据 · 本页面使用合成银行流水演示反洗钱（AML）可疑交易监测与人工合规审查流程，不含真实客户数据。',
  );

  const cards = w.findAll('[data-testid="aml-case-card"]');
  expect(cards).toHaveLength(3);
  for (const card of cards) {
    expect(card.text()).toContain('模拟数据');
  }
  expect(w.get('[data-testid="pending-count"]').text()).toBe('3');

  // 切换到「快进快出」规则筛选
  const rapidTab = w.findAll('[role="tab"]').find((b) => b.text().includes('快进快出'))!;
  await rapidTab.trigger('click');
  const filteredCards = w.findAll('[data-testid="aml-case-card"]');
  expect(filteredCards).toHaveLength(1);
  expect(filteredCards[0]!.text()).toContain('SIM-HK-8802');
});

it('勾选合规核对项并提交人工复核会调用 POST /api/v1/aml/cases/.../review 并更新状态', async () => {
  const w = mount(AmlPanel);
  await flushPromises();

  const checkboxes = w.findAll('[data-testid="aml-review-section"] input[type="checkbox"]');
  expect(checkboxes).toHaveLength(2);
  await checkboxes[0]!.setValue(true);
  await w.get('[aria-label="复核人"]').setValue('陈合规');
  await w.get('[aria-label="合规复核备注"]').setValue('确认存在化整为零特征，拟提交 STR');

  const confirmBtn = w.findAll('button').find((b) => b.text() === '确认可疑')!;
  await confirmBtn.trigger('click');
  await flushPromises();

  const reviewCall = mockApiFetch.mock.calls.find(([u]) => String(u).includes('/api/v1/aml/cases/') && String(u).endsWith('/review'));
  expect(reviewCall).toBeDefined();
  expect(reviewCall![0]).toBe('http://localhost:8000/api/v1/aml/cases/aml_20260415_SIM-HK-8801_structuring/review');
  expect(reviewCall![1]).toMatchObject({ method: 'POST' });
  expect(JSON.parse(String(reviewCall![1].body))).toEqual({
    action: 'confirmed_suspicious',
    checked_item_ids: ['hc_s1'],
    operator: '陈合规',
    note: '确认存在化整为零特征，拟提交 STR',
  });

  expect(w.get('[data-testid="detail-status"]').text()).toBe('已确认可疑');
  expect(w.get('[data-testid="pending-count"]').text()).toBe('2');
  expect(w.get('[data-testid="review-record"]').text()).toContain('陈合规');
});

it('切换到英文界面（lang = en）时顶部免责声明与复核状态完整翻译为英文', async () => {
  lang.value = 'en';
  const w = mount(AmlPanel);
  await flushPromises();

  const banner = w.get('[data-testid="aml-disclaimer"]');
  expect(banner.text()).toContain('Simulated data');
  expect(banner.text()).toContain(
    'Simulated data · Synthetic bank transactions for demonstrating AML suspicious-transaction monitoring and human compliance review. No real customer data is included.',
  );
  expect(w.get('[data-testid="detail-status"]').text()).toBe('Awaiting review');

  const confirmBtn = w.findAll('button').find((b) => b.text() === 'Confirm suspicious')!;
  await confirmBtn.trigger('click');
  await flushPromises();

  expect(w.get('[data-testid="detail-status"]').text()).toBe('Confirmed suspicious');
});
