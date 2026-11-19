"""
SEC 10-K 语料：抓取原文 → 抽取章节 → 输出带元数据的 sections.jsonl。

流程
  1. CIK 查询复用 Data/providers/us_stock.py（本地映射表）
  2. data.sec.gov/submissions 取 10-K 元数据（accession / filingDate / reportDate / 主文档）
  3. 原文 HTML 缓存到 RAG/corpus/raw/{TICKER}/{accession}.htm（已缓存则不再请求）
  4. 抽取 Item 1（业务）/ Item 1A（风险因素）/ Item 7（MD&A）
  5. 写 RAG/corpus/sections.jsonl，每行一个章节

章节定位的难点（都由 extract_sections 处理，见 Test/test_rag_sec_corpus.py）
  - 目录（TOC）里会先出现一遍所有 Item 标题；
  - 正文里有交叉引用，如 'see "Item 1A. Risk Factors"'；
  - 大小写（MSFT 全大写）、不换行空格 \\xa0、标题被拆成两行（"Item 1A." / "Risk Factors"）。
  策略：标题必须独占一行（不允许引号、不允许夹在句子里）；对每个结束标题取
  "紧挨着它之前的开始标题"，再在所有候选里取最长的一段 —— 目录项很短，自然被淘汰。

用法
  uv run python -m RAG.sec_corpus --tickers NVDA MSFT AAPL --num 2
"""

from __future__ import annotations

import argparse
import json
import re
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

RAG_DIR = Path(__file__).resolve().parent
CORPUS_DIR = RAG_DIR / "corpus"
RAW_DIR = CORPUS_DIR / "raw"
SECTIONS_PATH = CORPUS_DIR / "sections.jsonl"

DEFAULT_TICKERS = ["NVDA", "MSFT", "AAPL"]

# 标题分隔符：点、冒号、各种破折号、空白（含换行）
_SEP = r"[\s.:\-\u2013\u2014]*"

# section -> (标题, 开始标题正则, 结束标题正则)。正则作用于"整行"（见 _heading_positions）。
SECTION_SPECS: dict[str, tuple[str, str, str]] = {
    "1": (
        "Business",
        rf"item{_SEP}1{_SEP}business",
        rf"item{_SEP}1a{_SEP}risk{_SEP}factors",
    ),
    "1A": (
        "Risk Factors",
        rf"item{_SEP}1a{_SEP}risk{_SEP}factors",
        rf"item{_SEP}(?:1b{_SEP}unresolved|1c{_SEP}cybersecurity|2{_SEP}properties)",
    ),
    "7": (
        "Management's Discussion and Analysis",
        rf"item{_SEP}7{_SEP}management",
        rf"item{_SEP}(?:7a{_SEP}quantitative|8{_SEP}financial)",
    ),
}

# 章节过短视为抽取失败（目录项通常只有几个词）
MIN_SECTION_WORDS = 300


@dataclass
class FilingMeta:
    ticker: str
    company: str
    cik: str
    form: str
    accession: str
    filed_at: str  # YYYY-MM-DD
    period_of_report: str  # YYYY-MM-DD
    fiscal_year: int
    source_url: str


@dataclass
class Section:
    doc_id: str  # {ticker}:{accession}:{section}，稳定 id，用于引用与评测标注
    ticker: str
    company: str
    form: str
    fiscal_year: int
    period_of_report: str
    filed_at: str
    accession: str
    section: str
    section_title: str
    source_url: str
    text: str


# ── HTML → 纯文本 ────────────────────────────────────────────────────


_BLOCK_TAGS = [
    "p",
    "div",
    "br",
    "tr",
    "li",
    "table",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
]


def html_to_text(html: str) -> str:
    """去掉脚本与隐藏的 inline XBRL 头部；只在块级元素后换行。

    不能用 get_text("\\n")：它会在每个行内标签之间插换行。MSFT 的标题首字母用独立 <span>
    做小型大写，会被拆成 "RIS\\nK FACTORS"，正文句子也会被 <b>/<a> 拆断。
    """
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "head", "ix:header"]):
        tag.decompose()
    for tag in soup.select('[style*="display:none"], [style*="display: none"]'):
        tag.decompose()
    for tag in soup.find_all(_BLOCK_TAGS):
        tag.append("\n")
    for tag in soup.find_all(["td", "th"]):
        tag.append(" ")  # 表格单元格之间留空格，避免数字粘连

    raw = soup.get_text("").replace("\xa0", " ").replace("\u200b", "")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
    return "\n".join(ln for ln in lines if ln and not _is_noise_line(ln))


def _is_noise_line(line: str) -> bool:
    """页码、页眉页脚之类的噪声行。

    - 'Table of Contents'、纯页码
    - MSFT 每页页眉：'PART I' / 'Item 1A' / 'Item 2, 3, 4'（不带句点和标题，正式标题带句点）
    - AAPL 每页页脚：'Apple Inc. | 2025 Form 10-K | 4'
    """
    return bool(
        re.fullmatch(
            r"(?i)(table of contents|\d{1,3}|page \d+|[-\u2013\u2014\s\d]+"
            r"|part [iv]+|item \d+[a-c]?(?:, ?\d+[a-c]?)*"
            r"|.{0,60}\|\s*\d{4} form 10-k\s*\|\s*\d+)",
            line,
        )
    )


# ── 章节抽取 ──────────────────────────────────────────────────────────


def _heading_positions(text: str, pattern: str) -> list[int]:
    """返回"独占一行"的标题起始位置。允许标题跨两行（Item 1A. / Risk Factors）。"""
    # 行首 + 标题 + 同行剩余标题文字（如 "’s Discussion and Analysis ..."）。
    # 剩余部分不允许引号、长度有限，排除 'see "Item 1A. Risk Factors" for ...' 这类句内引用。
    rx = re.compile(rf"(?im)^[^\S\n]*{pattern}[^\n\"\u201c\u201d]{{0,120}}$")
    return [m.start() for m in rx.finditer(text)]


def extract_section(text: str, section: str) -> str | None:
    """抽取单个章节正文；找不到或过短返回 None。"""
    _, start_pat, end_pat = SECTION_SPECS[section]
    starts = _heading_positions(text, start_pat)
    ends = _heading_positions(text, end_pat)
    # 候选段 = 互为最近的 (开始, 结束)：
    #   s 是 e 之前最近的开始标题 → 排除正文交叉引用造成的"提前开始"
    #   e 是 s 之后最近的结束标题 → 7A 与 8 都在时取 7A，不把下一节吞进来
    # 再取最长的候选段：目录里的条目很短，自然淘汰。
    best: tuple[int, int] | None = None
    for e in ends:
        before = [s for s in starts if s < e]
        if not before:
            continue
        s = before[-1]
        if min(x for x in ends if x > s) != e:
            continue
        if best is None or (e - s) > (best[1] - best[0]):
            best = (s, e)
    if best is None:
        return None
    body = text[best[0] : best[1]].strip()
    # 去掉标题行本身（标题可能跨两行），正文从标题所在行的下一行开始
    m = re.match(rf"(?is)\s*{start_pat}[^\n]*\n?", body)
    body = body[m.end() :].strip() if m else body
    if len(body.split()) < MIN_SECTION_WORDS:
        return None
    return body


def extract_sections(text: str, sections: list[str] | None = None) -> dict[str, str]:
    out: dict[str, str] = {}
    for sec in sections or list(SECTION_SPECS):
        body = extract_section(text, sec)
        if body:
            out[sec] = body
    return out


# ── SEC 抓取 ──────────────────────────────────────────────────────────


def _client() -> httpx.Client:
    from config import get_settings

    ua = get_settings().sec_user_agent
    return httpx.Client(
        headers={"User-Agent": ua}, timeout=httpx.Timeout(30.0, connect=10.0)
    )


def list_filings(
    client: httpx.Client, ticker: str, form: str = "10-K", num: int = 2
) -> list[FilingMeta]:
    from Data.providers.us_stock import get_cik_code_by_symbol0rName

    cik = get_cik_code_by_symbol0rName(ticker)
    if not cik:
        raise ValueError(f"本地映射表中找不到 {ticker} 的 CIK")
    resp = client.get(f"https://data.sec.gov/submissions/CIK{cik.zfill(10)}.json")
    resp.raise_for_status()
    sub = resp.json()
    recent = sub["filings"]["recent"]
    metas: list[FilingMeta] = []
    for i, f in enumerate(recent["form"]):
        if f != form:  # 精确匹配，排除 10-K/A 修订版
            continue
        acc = recent["accessionNumber"][i]
        report_date = recent["reportDate"][i]
        metas.append(
            FilingMeta(
                ticker=ticker.upper(),
                company=sub.get("name", ticker),
                cik=cik,
                form=f,
                accession=acc,
                filed_at=recent["filingDate"][i],
                period_of_report=report_date,
                # 财年按报告期截止日所在年份（NVDA 2026-01-25 → FY2026，与公司口径一致）
                fiscal_year=int(report_date[:4]),
                source_url=(
                    f"https://www.sec.gov/Archives/edgar/data/{cik}/"
                    f"{acc.replace('-', '')}/{recent['primaryDocument'][i]}"
                ),
            )
        )
        if len(metas) >= num:
            break
    return metas


def fetch_html(client: httpx.Client, meta: FilingMeta, refresh: bool = False) -> str:
    path = RAW_DIR / meta.ticker / f"{meta.accession}.htm"
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8", errors="ignore")
    resp = client.get(meta.source_url)
    resp.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(resp.text, encoding="utf-8")
    time.sleep(0.2)  # SEC 限速 10 req/s，留足余量
    return resp.text


def build_corpus(
    tickers: list[str], num: int = 2, refresh: bool = False
) -> list[Section]:
    sections: list[Section] = []
    with _client() as client:
        for ticker in tickers:
            for meta in list_filings(client, ticker, num=num):
                text = html_to_text(fetch_html(client, meta, refresh=refresh))
                found = extract_sections(text)
                missing = sorted(set(SECTION_SPECS) - set(found))
                print(
                    f"{meta.ticker} FY{meta.fiscal_year} {meta.accession}: "
                    + ", ".join(
                        f"Item {k} {len(v.split())}词" for k, v in found.items()
                    )
                    + (f" | 缺失 {missing}" if missing else "")
                )
                for sec, body in found.items():
                    m = asdict(meta)
                    m.pop("cik")
                    sections.append(
                        Section(
                            doc_id=f"{meta.ticker}:{meta.accession}:{sec}",
                            section=sec,
                            section_title=SECTION_SPECS[sec][0],
                            text=body,
                            **m,
                        )
                    )
    return sections


def save_sections(sections: list[Section], path: Path = SECTIONS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for s in sections:
            f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")


def merge_sections(existing: list[Section], new: list[Section]) -> list[Section]:
    """按 doc_id 合并：同一章节用新内容覆盖，其余已有章节保留。"""
    merged = {s.doc_id: s for s in existing}
    merged.update({s.doc_id: s for s in new})
    return list(merged.values())


def load_sections(path: Path = SECTIONS_PATH) -> list[Section]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} 不存在，先运行 uv run python -m RAG.sec_corpus"
        )
    with path.open(encoding="utf-8") as f:
        return [Section(**json.loads(line)) for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description="抓取 SEC 10-K 并抽取章节")
    ap.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    ap.add_argument("--num", type=int, default=2, help="每只股票取最近几份 10-K")
    ap.add_argument("--refresh", action="store_true", help="忽略本地缓存重新下载")
    ap.add_argument(
        "--replace-all",
        action="store_true",
        help="用本次结果替换整个语料（默认合并，保留其它已有章节）",
    )
    args = ap.parse_args()
    sections = build_corpus(
        [t.upper() for t in args.tickers], num=args.num, refresh=args.refresh
    )
    if not args.replace_all and SECTIONS_PATH.exists():
        sections = merge_sections(load_sections(), sections)
    save_sections(sections)
    print(
        f"\n写入 {len(sections)} 个章节 → {SECTIONS_PATH.relative_to(RAG_DIR.parent)}"
    )


if __name__ == "__main__":
    main()
