"""
统一的Agent工具 - 基于Data.service
自动识别美股/A股/港股，无需区分工具
"""

import asyncio
from dataclasses import replace as dc_replace
import json
import sys
import os
from datetime import date, datetime, timedelta

# 添加项目根目录到 Python 路径（确保能导入 Data、RAG 等模块）
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from langchain.tools import tool
from pydantic import BaseModel, Field
from typing import Optional

from Data.service import InfoService
from Data.models import DataType

try:
    from Data.providers import us_stock, zh_stock, web_search
except ImportError:
    from Data.providers import us_stock, zh_stock, web_search

# 全局service实例（复用缓存）
_stock_service = InfoService(cache_ttl=300)

_CURRENCY = {"US": "USD", "CN": "CNY", "HK": "HKD"}
_HK_NO_FUNDAMENTALS = (
    "港股暂不支持公司描述、财报链接和财务报表，目前仅有行情与基础信息。"
    "请不要编造财务数字，可用 bocha_search 查找公开信息并注明来源。"
)


def _hk_unsupported(symbol: str) -> str:
    return json.dumps(
        {
            "symbol": symbol,
            "market_type": "HK",
            "supported": False,
            "message": _HK_NO_FUNDAMENTALS,
        },
        ensure_ascii=False,
        indent=2,
    )


def _resolve_symbol_offline(symbol: str) -> tuple[str, str]:
    """在不触发外部实时请求的前提下解析市场类型与标准化代码。"""
    try:
        return _stock_service._resolve(symbol)
    except Exception:
        return "US", (symbol or "").strip().upper()


class StockPriceArgs(BaseModel):
    symbol: str = Field(
        description="股票代码或名称，如：AAPL、600519、贵州茅台、0700.HK、恒生指数"
    )
    days: int = Field(default=30, description="获取多少天的数据，默认30天")


class StockInfoArgs(BaseModel):
    symbol: str = Field(
        description="股票代码或名称，如：AAPL、600519、贵州茅台、0700.HK、恒生指数"
    )


class WebSearchArgs(BaseModel):
    query: str = Field(description="搜索内容")
    freshness: str = Field(
        default="day",
        description="搜可填值 noLimit：不限（默认）、oneDay：一天内、oneWeek一周内、oneMonth：一个月内、oneYear：一年内",
    )
    count: int = Field(default=5, description="返回多少条结果，默认5条")
    summary: bool = Field(default=True, description="是否返回摘要，默认True")


@tool(args_schema=StockPriceArgs)
async def get_stock_price(
    symbol: str, days: int = 30, as_of_date: Optional[str] = None
) -> str:
    """
    获取股票历史价格数据（自动识别美股/A股/港股）

    支持输入格式：
    - 美股：AAPL, TSLA, BRK-B
    - A股代码：600519, 000001, sh600519
    - A股名称：贵州茅台, 平安银行
    - 港股：0700.HK, 00700, 腾讯；A+H 公司的港股请写代码或注明港股，如 1211.HK、比亚迪 港股
    - 港股指数：^HSI（恒生指数）, HSTECH.HK（恒生科技指数）, ^HSCE（国企指数）

    返回包含日期、开盘、最高、最低、收盘、成交量的JSON数据
    """
    try:
        from RAG.point_in_time import active_guard, effective_as_of

        # 添加延迟以避免并发请求超过 API 限制
        await asyncio.sleep(2)

        # 回测/历史回放模式下强制遵循绑定截断日期，避免前视泄漏
        resolved_as_of = effective_as_of(as_of_date)

        # 只请求必要区间的数据，避免一次性拉取过多历史数据
        end_date = (
            datetime.strptime(resolved_as_of, "%Y-%m-%d").date()
            if resolved_as_of
            else datetime.now().date()
        )
        end_date_str = end_date.strftime("%Y-%m-%d")
        start_date = end_date - timedelta(days=max(days * 2, 14))
        result = await _stock_service.fetch(
            symbol,
            [DataType.PRICE_DATA],
            start_date=start_date.strftime("%Y-%m-%d"),
            end_date=end_date_str,
        )

        if not result.price_data:
            return f"错误：无法获取 {result.symbol} 的价格数据"

        # 当未启用 PointInTimeGuard 但绑定了历史截断日时，防御性截断所有晚于截断日的行情
        price_rows = result.price_data
        if resolved_as_of and active_guard() is None:
            price_rows = [p for p in price_rows if str(p.date)[:10] <= end_date_str]
            if not price_rows:
                return f"错误：无法获取 {result.symbol} 截至 {end_date_str} 的价格数据"

        recent = price_rows[-days:] if len(price_rows) > days else price_rows
        prices = [
            {
                "date": p.date,
                "open": p.open,
                "high": p.high,
                "low": p.low,
                "close": p.close,
                "volume": p.volume,
            }
            for p in recent
        ]

        import json

        payload = {
            "symbol": result.symbol,
            "market_type": result.market_type,
            "currency": _CURRENCY.get(result.market_type, "CNY"),
            "data": prices,
        }
        if result.market_type == "HK" and len(prices) < min(days, 5):
            payload["note"] = (
                f"数据源只返回了 {len(prices)} 个交易日，不足以判断趋势或计算技术指标"
            )

        return json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
        )

    except Exception as e:
        return f"错误：{str(e)}"


@tool(args_schema=StockInfoArgs)
async def get_stock_basic_info(symbol: str) -> str:
    """
    获取股票基础信息（自动识别美股/A股/港股）

    返回：公司名称、交易所、货币、市场类型
    """
    try:
        from RAG.point_in_time import active_guard, effective_as_of

        bound_as_of = effective_as_of(None)
        pit_mode = bool(bound_as_of and active_guard() is None)
        result = await _stock_service.fetch(symbol, [DataType.BASIC_INFO])

        if not result.basic_info:
            return f"错误：无法获取 {result.symbol} 的基础信息"

        payload: dict[str, str | None] = {
            "symbol": result.basic_info.symbol,
            "name": result.basic_info.name,
            "exchange": result.basic_info.exchange,
            "currency": result.basic_info.currency,
            "market_type": result.basic_info.market_type,
        }
        if not pit_mode:
            payload["sector"] = result.basic_info.sector
            payload["industry"] = result.basic_info.industry

        return json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        )

    except Exception as e:
        return f"错误：{str(e)}"


@tool(args_schema=StockInfoArgs)
async def get_stock_company_info(symbol: str) -> str:
    """
    获取公司详细信息（业务描述、CEO、总部等）
    主要用于基本面分析
    """
    try:
        from RAG.point_in_time import active_guard, effective_as_of

        bound_as_of = effective_as_of(None)
        if bound_as_of and active_guard() is None:
            market_type, symbol_std = _resolve_symbol_offline(symbol)
            return json.dumps(
                {
                    "status": "blocked_point_in_time",
                    "symbol": symbol_std,
                    "market_type": market_type,
                    "as_of": bound_as_of,
                    "message": (
                        f"历史回测/会诊模式已绑定截断日期 {bound_as_of}，"
                        "当前公司简介与高管快照无历史时点版本，已禁用以防止前视泄漏（Lookahead Leakage）。"
                        f"请改用 search_filings（检索 {bound_as_of} 及之前披露的 10-K 年报原文）、"
                        "get_stock_financial_statements 或 get_stock_price。"
                    ),
                },
                ensure_ascii=False,
                indent=2,
            )

        result = await _stock_service.fetch(
            symbol, [DataType.BASIC_INFO, DataType.COMPANY_DESCRIPTION]
        )

        data: dict[str, str | None] = {
            "symbol": result.symbol,
            "market_type": result.market_type,
        }

        if result.basic_info:
            data["name"] = result.basic_info.name
            data["exchange"] = result.basic_info.exchange

        if result.company_description:
            desc = result.company_description
            data["description"] = desc.description
            data["ceo"] = desc.ceo
            data["headquarters"] = desc.headquarters
            data["founded"] = desc.founded
        elif result.market_type == "HK":
            data["description"] = _HK_NO_FUNDAMENTALS
        else:
            data["description"] = "暂无公司描述"

        return json.dumps(data, ensure_ascii=False, indent=2)

    except Exception as e:
        return f"错误：{str(e)}"


@tool(args_schema=StockInfoArgs)
async def get_stock_financial_report_links(symbol: str) -> str:
    """
    获取财务报告链接（用于下载完整报告）
    - 美股：返回10-K、10-Q的SEC官方链接
    - A股：返回财报查看链接
    - 港股：暂不支持

    适合需要查看完整PDF报告的场景
    """
    try:
        from RAG.point_in_time import active_guard, effective_as_of

        bound_as_of = effective_as_of(None)
        if bound_as_of and active_guard() is None:
            market_type, symbol_std = _resolve_symbol_offline(symbol)
            return json.dumps(
                {
                    "status": "blocked_point_in_time",
                    "symbol": symbol_std,
                    "market_type": market_type,
                    "as_of": bound_as_of,
                    "message": (
                        f"历史回测/会诊模式已绑定截断日期 {bound_as_of}，"
                        "最新财报下载链接未按历史披露日期过滤，已禁用以防止前视泄漏（Lookahead Leakage）。"
                        f"请改用 search_filings（检索 {bound_as_of} 及之前披露的 10-K 年报原文）"
                        "或 get_stock_financial_statements（按披露日过滤的历史财务报表）。"
                    ),
                },
                ensure_ascii=False,
                indent=2,
            )

        result = await _stock_service.fetch(symbol, [DataType.FINANCIAL_REPORT])

        if result.market_type == "HK":
            return _hk_unsupported(result.symbol)

        reports = [
            {
                "type": r.report_type,
                "filing_date": r.filing_date,
                "url": r.url,
                "title": r.title,
            }
            for r in result.financial_reports
        ]

        return json.dumps(
            {
                "symbol": result.symbol,
                "market_type": result.market_type,
                "reports": reports,
            },
            ensure_ascii=False,
            indent=2,
        )

    except Exception as e:
        return f"错误：{str(e)}"


MAX_TABLE_ROWS = 45


def _compact_rows(df) -> list[str]:
    """One text line per non-empty row, blank cells removed.

    SEC tables are mostly spacer columns. Dumped cell by cell they ran to thousands of
    lines, were spilled to a file, and the agent paged through them until it timed out.
    """
    lines: list[str] = []
    for row in df.values.tolist():
        cells = [str(c).strip() for c in row if c is not None and c == c]
        cells = [c for c in cells if c and c not in {"$", "%", ")", "None", "nan"}]
        if cells:
            lines.append(" | ".join(cells))
        if len(lines) == MAX_TABLE_ROWS:
            break
    return lines


@tool(args_schema=StockInfoArgs)
async def get_stock_financial_statements(symbol: str) -> str:
    """
    获取财务报表数据（收入表、资产负债表、现金流量表）
    - 美股：从最新10-Q提取三张财务报表的具体数据
    - A股：返回财务摘要（营收、利润、资产负债等）
    - 港股：暂不支持

    返回具体财务数字，用于分析和计算财务指标
    """
    try:
        from RAG.point_in_time import active_guard, effective_as_of

        bound_as_of = effective_as_of(None)
        if bound_as_of and active_guard() is None:
            market_type, symbol_std = _stock_service._resolve(symbol)
            if market_type != "US":
                return json.dumps(
                    {
                        "status": "blocked_point_in_time",
                        "symbol": symbol_std,
                        "market_type": market_type,
                        "as_of": bound_as_of,
                        "supported": False,
                        "message": (
                            f"该市场（{market_type}）缺乏带精确披露日期的历史时点财务报表，"
                            f"截至 {bound_as_of} 的历史回测/会诊模式下不可用以防止前视泄漏（Lookahead Leakage）。"
                        ),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            from Data.providers.sec_facts import fetch_company_facts, statements_as_of

            facts = await fetch_company_facts(symbol_std)
            lines = statements_as_of(facts, date.fromisoformat(bound_as_of))
            if not lines:
                return f"错误：{bound_as_of} 之前没有 {symbol_std} 的财务数据"
            return json.dumps(
                {
                    "symbol": symbol_std,
                    "market_type": "US",
                    "as_of": bound_as_of,
                    "source": "SEC XBRL（只含当日及之前已提交的文件）",
                    "statements": lines,
                },
                ensure_ascii=False,
            )

        # 先获取基础信息确定市场类型
        result = await _stock_service.fetch(symbol, [DataType.BASIC_INFO])
        market_type = result.market_type
        symbol_std = result.symbol

        if market_type == "HK":
            return _hk_unsupported(symbol_std)

        if market_type == "US":
            # 美股：提取10-Q中的财务表格
            categorized_tables, all_tables = await us_stock.get_financial_report(
                symbol_std
            )

            if not categorized_tables:
                return f"无法提取 {symbol_std} 的财务数据，可能是SEC网站访问限制或报告格式问题。"

            # 只保留关键的财务报表，过滤无关表格
            KEY_TABLES = ["Income_Statement", "Balance_Sheet", "Cash_Flow_Statement"]
            reports = {}

            for table_name, df in categorized_tables.items():
                # 只保留关键报表
                is_key_table = any(key in table_name for key in KEY_TABLES)
                if not is_key_table:
                    continue

                reports[table_name] = _compact_rows(df)

            # 如果没找到关键报表，返回提示
            if not reports:
                return json.dumps(
                    {
                        "symbol": symbol_std,
                        "market_type": "US",
                        "warning": "未识别出标准财务报表，原始数据包含多个表格",
                        "available_tables": list(categorized_tables.keys())[
                            :5
                        ],  # 只显示前5个表名
                    },
                    ensure_ascii=False,
                    indent=2,
                )

            return json.dumps(
                {
                    "symbol": symbol_std,
                    "market_type": "US",
                    "source": "SEC 10-Q Filing",
                    "reports": reports,
                    "note": f"已提取{len(reports)}张关键财务报表（收入表/资产负债表/现金流量表）",
                },
                ensure_ascii=False,
            )

        else:
            # A股：获取财务摘要
            df = await zh_stock.get_financial_report(symbol_std)

            if df is None or df.empty:
                return f"无法获取 {symbol_std} 的财务数据"

            # 转换为JSON格式
            records = (
                df.head(20).to_dict(orient="records") if hasattr(df, "to_dict") else []
            )

            return json.dumps(
                {
                    "symbol": symbol_std,
                    "market_type": "CN",
                    "source": "新浪财经",
                    "data": records,
                    "note": "A股财务摘要数据",
                },
                ensure_ascii=False,
                indent=2,
            )

    except Exception as e:
        return f"错误：{str(e)}"


@tool(args_schema=StockInfoArgs)
async def get_full_stock_analysis(symbol: str) -> str:
    """
    获取股票完整信息（价格+基础信息+公司描述+财务报告）
    适合需要全面分析的场景
    """
    try:
        from RAG.point_in_time import active_guard, effective_as_of

        resolved_as_of = effective_as_of(None)
        pit_mode = bool(resolved_as_of and active_guard() is None)
        data_types = (
            [DataType.BASIC_INFO, DataType.PRICE_DATA]
            if pit_mode
            else [
                DataType.BASIC_INFO,
                DataType.PRICE_DATA,
                DataType.COMPANY_DESCRIPTION,
                DataType.FINANCIAL_REPORT,
            ]
        )
        result = await _stock_service.fetch(
            symbol,
            data_types,
            end_date=resolved_as_of or None,
        )

        if pit_mode and resolved_as_of:
            filtered_prices = [
                p for p in result.price_data if str(p.date)[:10] <= resolved_as_of
            ]
            result = dc_replace(
                result,
                price_data=filtered_prices,
                company_description=None,
                financial_reports=[],
            )

        if result.market_type == "HK":
            return json.dumps(
                {**result.to_dict(), "note": _HK_NO_FUNDAMENTALS},
                ensure_ascii=False,
                indent=2,
            )

        # 使用已有的to_dict方法
        return result.to_json()

    except Exception as e:
        return f"错误：{str(e)}"


# ==================== 财报 RAG 检索工具 ====================


class FilingsSearchArgs(BaseModel):
    ticker: str = Field(
        description="美股代码，如 NVDA、MSFT、AAPL（也可填公司名，会自动映射）"
    )
    query: str = Field(
        description="要在年报里查的内容，中英文皆可，如：出口管制风险、客户集中度、数据中心收入增长原因"
    )
    sections: Optional[list[str]] = Field(
        default=None,
        description='章节过滤：["1"] 业务概览，["1A"] 风险因素，["7"] 管理层讨论与分析（MD&A）；不填 = 全部',
    )
    as_of: Optional[str] = Field(
        default=None,
        description="只检索该日期 YYYY-MM-DD 前已披露的年报；实时分析不填。回测时系统会强制限制在分析日之前",
    )
    k: int = Field(default=4, description="返回段落数，1-6，默认 4")


_FILINGS_ZH_NAMES = {
    "英伟达": "NVDA",
    "辉达": "NVDA",
    "微软": "MSFT",
    "苹果": "AAPL",
    "苹果公司": "AAPL",
}


@tool(args_schema=FilingsSearchArgs)
def search_filings(
    ticker: str,
    query: str,
    sections: Optional[list[str]] = None,
    as_of: Optional[str] = None,
    k: int = 4,
) -> str:
    """
    检索美股公司 SEC 10-K 年报原文（业务概览 / 风险因素 / 管理层讨论与分析），返回带编号 [E#] 的原文段落。

    适用：公司自己披露的风险、业务构成与竞争格局、管理层对业绩变化的解释。
    不适用：股价、实时新闻、精确财务数字（用 get_stock_financial_statements）。
    回答中使用这些内容时，在句末标注对应编号，如 [E237]；只能引用返回结果里出现的编号。
    返回"资料不足"时如实说明，不要编造。
    """
    symbol = (ticker or "").strip()
    # 只对财报库已收录的公司做中文名映射；不动全局 symbol_alias，避免影响其它路由（"苹果"可能指苹果概念股）
    symbol = _FILINGS_ZH_NAMES.get(symbol, symbol)
    try:
        resolved = us_stock.input2Symbol(symbol)
        if resolved:
            symbol = resolved
    except Exception:
        pass
    try:
        from RAG.point_in_time import effective_as_of
        from RAG.retriever import get_retriever

        result = get_retriever().search(
            query,
            ticker=symbol,
            sections=sections,
            as_of=effective_as_of(as_of),
            k=max(1, min(6, int(k))),
        )
        return result.to_prompt()
    except ImportError:
        return "[检索不可用] 财报 RAG 依赖未安装（uv sync --group rag）。请在不引用年报的情况下继续分析，并说明这一点。"
    except FileNotFoundError:
        return "[检索不可用] 财报索引尚未构建（python -m RAG.build_index）。请在不引用年报的情况下继续分析，并说明这一点。"
    except ValueError as e:  # 章节 / 日期不合法：让模型改参数重试，不能说成"资料不足"
        return f"[参数错误] {str(e)[:200]}。请修正参数后重试。"
    except Exception as e:  # Ollama 未启动等
        return f"[检索不可用] {type(e).__name__}: {str(e)[:160]}。请在不引用年报的情况下继续分析，并说明这一点。"


@tool(args_schema=WebSearchArgs)
async def bocha_search(
    query: str, freshness: Optional[str] = None, summary: bool = True, count: int = 5
) -> str:
    """
    使用 Bocha API 进行网络搜索，获取最新的金融信息和新闻

    Args:
        query: 搜索查询文本，如：最新的AAPL财报、当前的市场趋势等
        freshness: 可选，指定结果的新鲜度，如：day、week、month
        summary: 是否返回结果摘要，默认为True
        count: 返回结果数量，默认5条，最大10条

    Returns:
        JSON格式的搜索结果，包括标题、链接、摘要等信息
    """
    try:
        from RAG.point_in_time import effective_as_of

        bound_as_of = effective_as_of(None)
        if bound_as_of:
            return json.dumps(
                {
                    "status": "blocked_point_in_time",
                    "as_of": bound_as_of,
                    "message": (
                        f"历史回测/回放模式已绑定截断日期 {bound_as_of}，"
                        "已禁用实时网络搜索以防止前视泄漏（Lookahead Leakage）。"
                    ),
                    "query": query,
                },
                ensure_ascii=False,
            )

        result = await web_search.search(
            query=query,
            freshness=freshness or "noLimit",
            summary=summary,
            count=count,
        )
        return json.dumps(result, ensure_ascii=False, indent=2)
    except Exception as e:
        return json.dumps(
            {"status": "error", "message": f"网络搜索失败: {str(e)}", "query": query},
            ensure_ascii=False,
        )


# ==================== 工具列表 ====================

UNIFIED_STOCK_TOOLS = [
    get_stock_price,
    get_stock_basic_info,
    get_stock_company_info,
    get_stock_financial_report_links,  # 获取财报链接（SEC/交易所）
    get_stock_financial_statements,  # 获取财务报表数据（三张表）
    get_full_stock_analysis,
    search_filings,  # 财报 RAG：SEC 10-K 原文检索（带 [E#] 证据编号）
    bocha_search,  # 网络搜索工具
]


# ==================== 测试 ====================

if __name__ == "__main__":
    test = asyncio.run(
        bocha_search.ainvoke(
            {"query": "AAPL最新财报", "freshness": "day", "summary": True, "count": 3}
        )
    )
    print(test)
