import { flushPromises, mount, type VueWrapper } from '@vue/test-utils';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { MacroOverviewResponse } from '../../src/components/MacroPanel.vue';

const apiFetchMock = vi.fn();

vi.mock('../../src/utils/api', () => ({
  API_BASE: 'http://localhost:8000',
  apiFetch: (...args: unknown[]) => apiFetchMock(...args),
}));

import MacroPanel from '../../src/components/MacroPanel.vue';

const SAMPLE_OVERVIEW: MacroOverviewResponse = {
  success: true,
  updated_at: '2026-03-20T14:30:00+08:00',
  live_count: 4,
  total_count: 4,
  yield_spread_10y_3m: {
    spread: -0.25,
    bps: -25.0,
    us_10y: 4.10,
    us_3m: 4.35,
    unit: '%',
    inverted: true,
    status_label: '曲线倒挂（衰退预警）',
  },
  indicators: [
    {
      id: 'us_cpi',
      name: '美国 CPI 同比',
      region: 'US',
      category: '通胀',
      value: 2.5,
      previous: 2.6,
      change: -0.1,
      unit: '%',
      as_of: '2026-02-01',
      live: true,
      source_name: 'U.S. Bureau of Labor Statistics (FRED CPIAUCSL)',
      source_url: 'https://fred.stlouisfed.org/series/CPIAUCSL',
      history: [
        { date: '2025-09-01', value: 3.0 },
        { date: '2025-10-01', value: 2.8 },
        { date: '2025-11-01', value: 2.7 },
        { date: '2025-12-01', value: 2.7 },
        { date: '2026-01-01', value: 2.6 },
        { date: '2026-02-01', value: 2.5 },
      ],
      impact_summary: '直接牵动美联储利率路径与长端美债收益率。',
      affected_holdings: [
        {
          symbol: 'NVDA',
          name: 'NVIDIA',
          portfolio_name: '北美科技成长组合',
          weight: 0.14,
          sensitivity: '高',
          note: '通胀超预期直接推高美债收益率，触发科技算力板块估值重定价',
        },
        {
          symbol: 'MSFT',
          name: 'Microsoft',
          portfolio_name: '北美科技成长组合',
          weight: 0.12,
          sensitivity: '高',
          note: 'CPI 上行延后降息预期，对高倍数软件资产估值构成压力',
        },
      ],
    },
    {
      id: 'hk_hibor_1m',
      name: '香港 1M HIBOR',
      region: 'HK',
      category: '流动性',
      value: 3.44,
      previous: 3.46,
      change: -0.02,
      unit: '%',
      as_of: '2026-03-20',
      live: true,
      source_name: '香港金融管理局 (HKMA Open API)',
      source_url: 'https://apidocs.hkma.gov.hk/',
      history: [
        { date: '2026-01-09', value: 3.62 },
        { date: '2026-01-23', value: 3.55 },
        { date: '2026-02-06', value: 3.48 },
        { date: '2026-02-20', value: 3.51 },
        { date: '2026-03-06', value: 3.46 },
        { date: '2026-03-20', value: 3.44 },
      ],
      impact_summary: '港元拆息与按揭利率定价核心，在联系汇率制下紧密跟随美元流动性。',
      affected_holdings: [
        {
          symbol: 'TSM',
          name: 'TSMC',
          portfolio_name: '半导体产业链组合',
          weight: 0.13,
          sensitivity: '高',
          note: '亚太离岸流动性与港元拆息联动外资对亚洲芯片龙头风险偏好',
        },
      ],
    },
    {
      id: 'cn_lpr_1y',
      name: '中国 1 年期 LPR',
      region: 'CN',
      category: '利率',
      value: 3.0,
      previous: 3.0,
      change: 0.0,
      unit: '%',
      as_of: '2026-03-20',
      live: true,
      source_name: '中国人民银行',
      source_url: 'https://www.pbc.gov.cn/',
      history: [
        { date: '2025-05-20', value: 3.0 },
        { date: '2025-08-20', value: 3.0 },
        { date: '2025-11-20', value: 3.0 },
        { date: '2026-01-20', value: 3.0 },
        { date: '2026-02-20', value: 3.0 },
        { date: '2026-03-20', value: 3.0 },
      ],
      impact_summary: '中国企业中短期贷款定价基准。',
      affected_holdings: [
        {
          symbol: 'ASML',
          name: 'ASML',
          portfolio_name: '半导体产业链组合',
          weight: 0.12,
          sensitivity: '高',
          note: '1Y LPR 下调降低中国晶圆厂与制造业融资成本，利好设备资本开支',
        },
      ],
    },
    {
      id: 'us_10y',
      name: '美国 10 年期国债收益率',
      region: 'US',
      category: '利率',
      value: 4.10,
      previous: 4.15,
      change: -0.05,
      unit: '%',
      as_of: '2026-03-20',
      live: true,
      source_name: 'Yahoo Finance (^TNX)',
      source_url: 'https://finance.yahoo.com/quote/%5ETNX',
      history: [
        { date: '2026-01-09', value: 4.27 },
        { date: '2026-01-23', value: 4.24 },
        { date: '2026-02-06', value: 4.19 },
        { date: '2026-02-20', value: 4.25 },
        { date: '2026-03-06', value: 4.15 },
        { date: '2026-03-20', value: 4.10 },
      ],
      impact_summary: '权益资产 DCF 估值的核心分母。',
      affected_holdings: [
        {
          symbol: 'NVDA',
          name: 'NVIDIA',
          portfolio_name: '北美科技成长组合',
          weight: 0.14,
          sensitivity: '高',
          note: '10Y 美债为权益 DCF 定价核心分母',
        },
      ],
    },
  ],
  upcoming_releases: [
    {
      macro_id: 'US_NFP_20270108',
      category: 'NFP',
      title: '美国 2026 年 12 月非农就业报告',
      release_date: '2027-01-08',
      release_time_bj: '2027-01-08T21:30:00+08:00',
      status: 'upcoming',
      days_left: 5,
      hours_left: 4,
      countdown_label: '5 天 4 小时后',
      previous: 151,
      forecast: 145,
      actual: null,
      unit: '千人',
      related_symbols: ['NVDA', 'MSFT'],
      affected_sectors: ['Semiconductors'],
      source_name: 'BLS',
      source_url: 'https://www.bls.gov/',
    },
    {
      macro_id: 'US_CPI_20270113',
      category: 'CPI',
      title: '美国 2026 年 12 月 CPI 通胀数据',
      release_date: '2027-01-13',
      release_time_bj: '2027-01-13T21:30:00+08:00',
      status: 'upcoming',
      days_left: 10,
      hours_left: 4,
      countdown_label: '10 天 4 小时后',
      previous: 2.5,
      forecast: 2.4,
      actual: null,
      unit: '%',
      related_symbols: ['NVDA', 'AAPL'],
      affected_sectors: ['Semiconductors'],
      source_name: 'BLS',
      source_url: 'https://www.bls.gov/',
    },
  ],
  recent_releases: [],
  rate_timeline: [
    {
      date: '2022-06-15',
      action: 'hike',
      bps: 75,
      rate_after: 1.75,
      summary: '应对通胀峰值，单次加息 75bp',
    },
    {
      date: '2024-05-01',
      action: 'hold',
      bps: 0,
      rate_after: 5.50,
      summary: '维持高位利率不变',
    },
    {
      date: '2024-11-07',
      action: 'cut',
      bps: -25,
      rate_after: 4.75,
      summary: '温和降息 25bp',
    },
  ],
};

const jsonResponse = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });

let wrapper: VueWrapper;

async function mountPanel() {
  wrapper = mount(MacroPanel);
  await flushPromises();
}

beforeEach(() => {
  apiFetchMock.mockReset();
  apiFetchMock.mockResolvedValue(jsonResponse(SAMPLE_OVERVIEW));
});

afterEach(() => {
  wrapper?.unmount();
});

describe('MacroPanel', () => {
  it('渲染宏观指标、利差徽章、发布倒计时与 FOMC 利率周期时间轴', async () => {
    await mountPanel();

    expect(apiFetchMock).toHaveBeenCalledWith('http://localhost:8000/api/v1/macro/overview');

    // 4 张指标卡片全部渲染，且带实时标签与迷你 sparkline
    const cards = wrapper.findAll('.indicator-card');
    expect(cards).toHaveLength(4);
    expect(wrapper.text()).toContain('美国 CPI 同比');
    expect(wrapper.text()).toContain('香港 1M HIBOR');
    expect(wrapper.text()).toContain('中国 1 年期 LPR');
    expect(wrapper.text()).toContain('实时');
    expect(wrapper.findAll('.sparkline path')).toHaveLength(4);

    // 收益率利差徽章
    const spread = wrapper.get('[data-testid="yield-spread"]');
    expect(spread.text()).toContain('-0.25%');
    expect(spread.text()).toContain('曲线倒挂');

    // 倒计时卡片
    const releases = wrapper.findAll('[data-testid="release-card"]');
    expect(releases).toHaveLength(2);
    expect(releases[0]!.text()).toContain('5 天 4 小时后');
    expect(releases[1]!.text()).toContain('10 天 4 小时后');

    // FOMC 时间轴包含 +75bp / 维持 / -25bp
    const timeline = wrapper.get('[data-testid="fomc-timeline"]');
    expect(timeline.text()).toContain('+75bp');
    expect(timeline.text()).toContain('维持');
    expect(timeline.text()).toContain('-25bp');
  });

  it('数据源不可用时显示暂无数据，不显示利差和图表', async () => {
    const [first, ...rest] = SAMPLE_OVERVIEW.indicators;
    apiFetchMock.mockResolvedValue(
      jsonResponse({
        ...SAMPLE_OVERVIEW,
        yield_spread_10y_3m: null,
        indicators: [
          { ...first!, value: null, previous: null, change: null, as_of: null, live: false, history: [] },
          ...rest,
        ],
      }),
    );
    await mountPanel();

    const card = wrapper.get('[data-indicator-id="us_cpi"]');
    expect(card.text()).toContain('暂无数据');
    expect(card.text()).toContain('未获取');
    expect(wrapper.find('[data-testid="yield-spread"]').exists()).toBe(false);
    const detail = wrapper.get('[data-testid="indicator-detail"]');
    expect(detail.text()).toContain('暂无数据');
    expect(detail.text()).toContain('NVIDIA');
    expect(detail.find('.trend-svg').exists()).toBe(false);
  });

  it('按区域筛选过滤指标卡片并联动更新详情面板', async () => {
    await mountPanel();

    const tabs = wrapper.findAll('[role="tab"]');
    const hkTab = tabs.find((t) => t.text().includes('香港'))!;
    await hkTab.trigger('click');

    expect(wrapper.findAll('.indicator-card')).toHaveLength(1);
    expect(wrapper.get('.indicator-card').attributes('data-indicator-id')).toBe('hk_hibor_1m');
    expect(wrapper.get('[data-testid="indicator-detail"]').text()).toContain('香港 1M HIBOR');
    expect(wrapper.get('[data-testid="indicator-detail"]').text()).toContain('TSMC');

    const cnTab = tabs.find((t) => t.text().includes('中国大陆'))!;
    await cnTab.trigger('click');
    expect(wrapper.findAll('.indicator-card')).toHaveLength(1);
    expect(wrapper.get('[data-testid="indicator-detail"]').text()).toContain('中国 1 年期 LPR');
    expect(wrapper.get('[data-testid="indicator-detail"]').text()).toContain('ASML');
  });

  it('点击指标卡片切换趋势图与受影响组合持仓，点击「分析」触发 analyze 事件', async () => {
    await mountPanel();

    // 默认选中第一项 us_cpi，展示 NVDA / MSFT
    const detail = wrapper.get('[data-testid="indicator-detail"]');
    expect(detail.text()).toContain('美国 CPI 同比');
    expect(detail.text()).toContain('NVIDIA');
    expect(detail.find('.trend-svg path.trend-line').exists()).toBe(true);

    // 点击香港 1M HIBOR 卡片
    await wrapper.get('[data-indicator-id="hk_hibor_1m"]').trigger('click');
    expect(detail.text()).toContain('香港 1M HIBOR');
    expect(detail.text()).toContain('TSMC');
    expect(detail.text()).toContain('半导体产业链组合');

    // 悬停某个趋势点会更新读数
    const dots = detail.findAll('.trend-dot');
    expect(dots.length).toBe(6);
    await dots[0]!.trigger('mouseenter');
    expect(wrapper.get('[data-testid="chart-readout"]').text()).toContain('2026-01-09');
    expect(wrapper.get('[data-testid="chart-readout"]').text()).toContain('3.62%');

    // 点击「分析」按钮触发 analyze 事件
    const analyzeBtn = detail.findAll('button').find((b) => b.text() === '分析')!;
    await analyzeBtn.trigger('click');
    expect(wrapper.emitted('analyze')).toEqual([['TSM', 'TSMC']]);
  });

  it('点击刷新发送 refresh=true，且请求失败时展示错误提示与重试', async () => {
    apiFetchMock.mockResolvedValueOnce(jsonResponse({ detail: '宏观服务维护中' }, 503));
    await mountPanel();

    expect(wrapper.get('[role="alert"]').text()).toContain('宏观服务维护中');

    apiFetchMock.mockResolvedValueOnce(jsonResponse(SAMPLE_OVERVIEW));
    const retryBtn = wrapper.findAll('button').find((b) => b.text() === '重试')!;
    await retryBtn.trigger('click');
    await flushPromises();

    expect(apiFetchMock).toHaveBeenLastCalledWith(
      'http://localhost:8000/api/v1/macro/overview?refresh=true',
    );
    expect(wrapper.find('[role="alert"]').exists()).toBe(false);
    expect(wrapper.findAll('.indicator-card')).toHaveLength(4);
  });

  it('滞后指标显示月报归档、四舍五入为零显示持平、非 JSON 502 正常报错且近期记录展示公布值', async () => {
    apiFetchMock.mockResolvedValueOnce(
      new Response('<html>502 Bad Gateway</html>', {
        status: 502,
        headers: { 'Content-Type': 'text/html' },
      }),
    );
    await mountPanel();
    expect(wrapper.get('[role="alert"]').text()).toContain('502');

    const [first, second, ...rest] = SAMPLE_OVERVIEW.indicators;
    apiFetchMock.mockResolvedValueOnce(
      jsonResponse({
        ...SAMPLE_OVERVIEW,
        upcoming_releases: [],
        recent_releases: [
          {
            macro_id: 'US_CPI_20261210',
            category: 'CPI',
            title: '美国 11 月 CPI 同比',
            release_date: '2026-12-10',
            release_time_bj: '2026-12-10T21:30:00+08:00',
            status: 'released',
            days_left: 0,
            hours_left: 0,
            countdown_label: '已公布',
            previous: 3.6,
            forecast: 3.7,
            actual: 3.73,
            unit: '%',
            related_symbols: ['NVDA'],
            affected_sectors: ['Semiconductors'],
            source_name: 'BLS',
            source_url: 'https://www.bls.gov/',
          },
        ],
        indicators: [
          { ...first!, change: -0.004 },
          { ...second!, id: 'hk_hibor_3m', name: '香港 3M HIBOR', stale: true, as_of: '2026-11-30' },
          ...rest,
        ],
      }),
    );
    const retryBtn = wrapper.findAll('button').find((b) => b.text() === '重试')!;
    await retryBtn.trigger('click');
    await flushPromises();

    expect(wrapper.get('[data-indicator-id="us_cpi"]').text()).toContain('持平');
    expect(wrapper.get('[data-indicator-id="us_cpi"]').text()).not.toContain('-0.00%');
    expect(wrapper.get('[data-indicator-id="hk_hibor_3m"]').text()).toContain('月报归档');
    expect(wrapper.get('[data-testid="release-card"]').text()).toContain('公布值 3.73%');
  });

  it('每张指标卡片都能直接收藏，点星标不会切换选中的指标', async () => {
    const w = mount(MacroPanel, { props: { bare: true } });
    await flushPromises();
    const cards = w.findAll('.cell');
    const chosen = w.get('.indicator-card.active').attributes('data-indicator-id');
    const last = cards[cards.length - 1]!;
    expect(cards.every((c) => c.find('.star').exists())).toBe(true);
    apiFetchMock.mockClear();
    await last.get('.star').trigger('click');
    const [url, init] = apiFetchMock.mock.calls[0]!;
    expect(url).toContain('/mine/stars');
    expect(JSON.parse(init.body)).toMatchObject({ kind: 'indicator', key: last.get('.indicator-card').attributes('data-indicator-id') });
    expect(w.get('.indicator-card.active').attributes('data-indicator-id')).toBe(chosen);
    w.unmount();
  });
});
