export const VIEWS = {
  chat: '智能对话',
  market: '市场动态',
  mine: '我的',
  risk: '风险指挥中心',
  studio: 'Agent 编排',
  runs: '运行记录',
  backtest: '回测',
  eval: '评测',
  rules: '规则',
  settings: '设置',
} as const;
export type View = keyof typeof VIEWS;
