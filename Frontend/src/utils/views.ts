export const VIEWS = {
  chat: '智能对话',
  holdings: '我的持仓',
  risk: '风险指挥中心',
  aml: '可疑交易',
  studio: 'Agent 编排',
  market: '行情',
  macro: '宏观监控',
  backtest: '回测',
  eval: '评测',
  rules: '规则',
  settings: '设置',
} as const;
export type View = keyof typeof VIEWS;
