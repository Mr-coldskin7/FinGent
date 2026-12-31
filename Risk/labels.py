"""Chinese display names (contract: agent_label, consultation step titles)."""

from __future__ import annotations

AGENT_LABELS = {
    "anomaly-attribution": "异动归因分析师",
    "macro-analyst": "宏观分析师",
    "technical-nerd": "技术面分析师",
    "morefit": "基本面分析师",
    "sentiment-analyzer": "舆情分析师",
    "risk-manager": "风控分析师",
    "stock-screener": "选股筛选员",
    "debate": "多空辩论",
    "stress-test": "压力测试",
    "voting": "风险委员会汇总",
    "aml-analyst": "交易分析员",
    "aml-compliance": "合规官",
    "aml-sceptic": "反方复核员",
}

TOOL_TITLES = {
    "get_stock_price": "检索行情",
    "get_stock_basic_info": "查询基础信息",
    "get_stock_company_info": "查询公司业务",
    "get_stock_financial_statements": "提取财务报表",
    "get_stock_financial_report_links": "查找财报链接",
    "search_filings": "检索年报原文",
    "bocha_search": "搜索网络新闻",
    "search_stock_news": "检索个股新闻",
    "analyze_news_sentiment": "分析新闻情绪",
    "get_market_sentiment": "读取市场情绪",
    "get_sector_sentiment": "读取行业情绪",
    "get_macro_snapshot": "读取宏观市场快照",
    "get_macro_indicators": "读取宏观数据和日程",
    "get_financial_news": "读取财经新闻",
    "calculate_var": "计算在险价值 VaR",
    "calculate_portfolio_risk_metrics": "计算波动与回撤",
    "calculate_position_size": "测算仓位上限",
    "assess_liquidity_risk": "评估流动性风险",
    "calculate_correlation_matrix": "计算相关性",
    "list_stock_universe": "列出候选股票",
    "screen_stocks": "筛选股票",
    "fuzzy_search_us_symbols": "查找股票代码",
}


def agent_label(name: str) -> str:
    from LLM.studio import display_name

    return display_name(name) or AGENT_LABELS.get(name, name)
