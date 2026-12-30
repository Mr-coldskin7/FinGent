/** 官网文字。每条是 [中文, English]；改文案只改这里。 */
export type Text = readonly [zh: string, en: string];

export const REPO = 'https://github.com/Mr-coldskin7/FinGent';
export const doc = (name: string) => `${REPO}/blob/main/${name}`;

export const NAV: { id: string; name: Text }[] = [
  { id: 'features', name: ['功能', 'Features'] },
  { id: 'how', name: ['工作过程', 'How it works'] },
  { id: 'demo', name: ['演示', 'Demo'] },
  { id: 'start', name: ['开始使用', 'Get started'] },
];

export const HERO = {
  title: ['一组 Agent 盯着持仓，\n有风险时告诉你', 'A team of agents that watches your holdings for risk'] as Text,
  lead: [
    'FinGent 检查行情、公告、宏观数据和新闻。出现异常时，几个分析角色分头查证，意见相反就辩论，最后给出带证据的风险提示，由你确认。',
    'FinGent checks prices, filings, macro data and news. When something looks wrong, several analyst agents investigate, debate if they disagree, and hand you a risk alert with evidence to confirm.',
  ] as Text,
};

/** name 对应 LLM/skills 里的角色，头像和应用里相同 */
export const TEAM: { name: string; label: Text; does: Text }[] = [
  { name: 'macro-analyst', label: ['宏观', 'Macro'], does: ['通胀、利率和就业数据怎样传到股票', 'How inflation, rates and jobs data reach stocks'] },
  { name: 'anomaly-attribution', label: ['异动归因', 'Price moves'], does: ['为什么大涨大跌，哪些已证实', 'Why a stock jumped or fell, and what is confirmed'] },
  { name: 'technical-nerd', label: ['技术面', 'Technical'], does: ['走势、成交量和关键价位', 'Trend, volume and key price levels'] },
  { name: 'morefit', label: ['基本面', 'Fundamental'], does: ['业务、现金流和估值', 'Business, cash flow and valuation'] },
  { name: 'sentiment-analyzer', label: ['舆情', 'Sentiment'], does: ['新闻情绪和市场温度', 'News mood and market temperature'] },
  { name: 'risk-manager', label: ['风控', 'Risk'], does: ['仓位、最大亏损和流动性', 'Position size, worst loss and liquidity'] },
];

export const FEATURES: { shot: string; size: [number, number]; title: Text; text: Text; points: Text[] }[] = [
  {
    shot: 'holdings', size: [1488, 564],
    title: ['跟踪自己的持仓', 'Follow your own holdings'],
    text: ['登录后按股数或金额添加美股、港股和 A 股，新闻和公告集中在一页，点一下就能发起会诊。', 'Log in and add US, Hong Kong and mainland stocks by shares or amount. Their news and filings are on one page, one click away from a consultation.'],
    points: [['每只股票单独决定要不要让 Agent 知道', 'Decide for each stock whether the agents may know about it'], ['每个账号只看得到自己的持仓', 'Each account sees only its own holdings']],
  },
  {
    shot: 'studio', size: [1488, 1059],
    title: ['自己安排 Agent 团队', 'Arrange your own team of agents'],
    text: ['在画布上连线，决定谁先分析、谁能看到谁的结论。可以新建角色，也可以把本地的 skill 导入成角色。', 'Connect agents on a canvas to decide who goes first and who sees whose conclusions. Create new agents, or import a skill from your computer.'],
    points: [['没有连线的角色同时工作', 'Agents without a line between them work at the same time'], ['保存后在对话里也能选用', 'Saved workflows are available in chat too']],
  },
  {
    shot: 'strategy', size: [930, 849],
    title: ['用自己的话写回测策略', 'Describe a backtest strategy in plain words'],
    text: ['说出什么时候买、什么时候卖，助手整理成规则给你核对。保存后就能回测、调参数。', 'Say when to buy and when to sell. The assistant turns it into rules for you to check, then you can run and tune them.'],
    points: [['只生成规则数据，不执行代码', 'It only produces rules as data and never runs code'], ['做不到的条件会直接告诉你', 'It tells you when a condition is not possible']],
  },
  {
    shot: 'backtest', size: [1473, 900],
    title: ['看清策略到底有没有用', 'See whether a strategy really helps'],
    text: ['收盘后决策，次日开盘成交，计入手续费和滑点，并和一直持有、大盘放在一起比较。', 'Decisions are made after the close and filled at the next open, with fees and slippage, next to simply holding the stock and the market index.'],
    points: [['决策时只能看到当天和以前的行情', 'A decision only sees prices up to that day'], ['成交太少、不足以说明问题时会提醒', 'It warns you when there are too few trades to judge']],
  },
];

export const STEPS: { title: Text; text: Text }[] = [
  { title: ['发现异常', 'Spot it'], text: ['哨兵检查股价和成交量、SEC 公告、宏观日历和新闻。', 'The sentinel checks prices and volume, SEC filings, the macro calendar and news.'] },
  { title: ['分头查证', 'Investigate'], text: ['几个角色同时分析，各自取数据，写明依据。', 'Several agents work at the same time, fetch their own data and state their reasons.'] },
  { title: ['意见相反就辩论', 'Debate'], text: ['正反两方互相回应，没解决的问题留给人判断。', 'Both sides answer each other. Open questions are left for a person.'] },
  { title: ['压力测试和定级', 'Test and rate'], text: ['估算对持仓的影响，由固定规则给出风险等级。', 'The effect on your holdings is estimated, and fixed rules set the risk level.'] },
  { title: ['由你确认', 'You decide'], text: ['确认或忽略预警，也可以推送到飞书和企业微信。', 'Confirm or ignore the alert. It can also be sent to Feishu and WeCom.'] },
];

export const TRAITS: { title: Text; text: Text }[] = [
  { title: ['模型不决定风险等级', 'The model does not set the risk level'], text: ['等级由固定规则计算，同样的输入得到同样的等级。', 'Fixed rules do, so the same input always gives the same level.'] },
  { title: ['结论可以查证', 'Conclusions can be checked'], text: ['引用带编号，点开能看到公告原文和来源。', 'Citations are numbered and open the original filing and its source.'] },
  { title: ['过程看得见', 'You can watch it think'], text: ['谁在查什么、调用了什么工具，页面上实时显示。', 'The page shows live who is checking what, and with which tool.'] },
  { title: ['在自己的电脑上运行', 'Runs on your own computer'], text: ['用自己的模型 Key，数据存在本地数据库。提问内容会发给你选的模型服务。', 'Use your own model key and a local database. Questions go to the model provider you choose.'] },
];

export const COMMANDS = `git clone https://github.com/Mr-coldskin7/FinGent.git
cd FinGent
uv sync
npm --prefix Frontend ci
cp .env.example .env
uv run uvicorn api_server:app --port 8000
npm --prefix Frontend run dev`;

export const DOCS: { file: string; name: Text }[] = [
  { file: 'docs/RISK.md', name: ['风险会诊与 Agent 编排', 'Risk consultation and agent studio'] },
  { file: 'docs/BACKTEST.md', name: ['回测', 'Backtesting'] },
  { file: 'docs/AGENTIC.md', name: ['Agent 引擎', 'Agent engine'] },
  { file: 'docs/TESTING.md', name: ['测试与评测', 'Testing and evaluation'] },
];
