// 回测相关类型定义（后端：Trade/runner.py，说明见 docs/BACKTEST.md）

export type BacktestMode = 'strategy' | 'agent';
export type BacktestSplit = 'none' | 'holdout' | 'walk_forward';

export interface BacktestRequest {
  mode: BacktestMode;
  symbol: string;
  start: string;
  end?: string;
  initial_cash: number;
  commission: number;
  slippage: number;
  position_cap: number;
  rebalance_threshold: number;
  /** 决策频率；行情始终是日线 */
  interval: 'daily' | 'weekly' | 'monthly' | 'annually';
  session_id?: string;
  // 代码策略
  strategy: string;
  params: Record<string, number>;
  split: BacktestSplit;
  oos_start?: string;
  folds: number;
  // Agent
  agents: string[];
  repeats: number;
  anonymize: boolean;
  min_confidence: number;
  temperature: number;
  max_model_calls: number;
}

export interface StrategyParam {
  name: string;
  label: string;
  default: number;
  min: number;
  max: number;
  integer: boolean;
}

export type RuleLines = Record<'zh' | 'en', string[]>;
export interface StrategyInfo { name: string; label: string; description: string; params: StrategyParam[]; own?: boolean }
/** 用户自己新增的策略：spec 是规则数据，lines 是它的文字说明 */
export interface OwnStrategy extends StrategyInfo { own: true; spec: Record<string, unknown>; lines: RuleLines }

export interface BacktestOptions {
  strategies: (StrategyInfo | OwnStrategy)[];
  agents: { name: string; description: string }[];
  default_agents: string[];
  model: string;
  model_cutoff: string | null;
  max_model_calls_limit: number;
}

export interface BacktestMetrics {
  start?: string;
  end?: string;
  total_return: number | null;
  ann_return: number | null;
  ann_vol: number | null;
  sharpe: number | null;
  max_drawdown: number | null;
  exposure: number | null;
  annual_turnover: number | null;
  trade_count: number;
  hit_rate: number | null;
}

/** 一段区间的成绩，附同区间的基准 */
export interface BacktestBlock {
  metrics: BacktestMetrics;
  benchmarks: Record<string, { label: string; metrics: BacktestMetrics }>;
}

export interface BacktestSegment extends BacktestBlock {
  key: string;
  label: string;
}

export interface BacktestNotice {
  level: 'info' | 'warning' | 'danger';
  text: string;
}

export interface BacktestTrade {
  date: string;
  signal_date: string;
  side: 'buy' | 'sell';
  shares: number;
  price: number;
  cost: number;
  reason?: string;
}

export interface CallEstimate {
  decision_dates: number;
  roles: number;
  repeats: number;
  cached_decisions: number;
  minimum_calls: number;
  estimated_calls: number;
  limit: number;
}

export interface WalkForwardFold {
  train: { start: string; end: string };
  test: { start: string; end: string };
  params: Record<string, number>;
  train_sharpe: number;
  test_sharpe: number | null;
  test_return: number | null;
}

export interface BacktestResult extends BacktestBlock {
  mode: BacktestMode;
  symbol: string;
  currency: string;
  period: { start: string; end: string };
  segments: BacktestSegment[];
  notices: BacktestNotice[];
  trades: BacktestTrade[];
  start_value: number;
  end_value: number;
  pnl: number;
  total_return_pct: number;
  annual_return_pct: number | null;
  max_drawdown_pct: number | null;
  sharpe_ratio: number | null;
  total_trades: number;
  win_rate_pct: number | null;
  last_signal?: {
    vote: string;
    confidence: number;
    target_position_pct: number;
  } | null;
  walk_forward?: { folds: WalkForwardFold[]; trials: number };
  agent?: { model_calls: number; cache_hits: number };
  variance?: { runs: number; mean: number; stdev: number; vote_agreement: number | null } | null;
}

export interface DailyUpdate {
  date: string;
  cash: number;
  portfolio_value: number;
  position_size: number;
  avg_cost: number;
  // OHLCV 数据
  open_price?: number;
  high_price?: number;
  low_price?: number;
  close_price: number;
  volume?: number;
  signal?: {
    vote: string;
    confidence: number;
    target_position_pct: number;
    reason?: string;
  };
  day_number: number;
}

export const DEFAULT_BACKTEST_CONFIG: BacktestRequest = {
  mode: 'strategy',
  symbol: 'AAPL',
  start: '2022-01-01',
  end: '',
  initial_cash: 10000,
  commission: 0.001,
  slippage: 0.0005,
  position_cap: 1,
  rebalance_threshold: 0.02,
  interval: 'daily',
  strategy: 'ma_cross',
  params: {},
  split: 'none',
  oos_start: '',
  folds: 4,
  agents: [],
  repeats: 1,
  anonymize: false,
  min_confidence: 0,
  temperature: 0,
  max_model_calls: 100,
};
