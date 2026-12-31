"""Tables people import from their own computer: bank records, payments, companies, holdings.

A file is read here and nowhere else. Every row is checked; a row that cannot be read is
reported with its line number and left out, never guessed. Imported rows belong to one account.
"""

from __future__ import annotations

import csv
import io
import json
import re
import uuid
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, time
from typing import Any, Literal
from zoneinfo import ZoneInfo

from Sentinel.payments import Payment
from Sentinel.store import SentinelStore
from Sentinel.suspicious_tx import _UNITS_PER_USD, BankTransaction

HK = ZoneInfo("Asia/Hong_Kong")
MAX_BYTES = 2_000_000
MAX_UNPACKED = 50_000_000
MAX_ROWS = 5000
MAX_FILES = 20
MAX_ERRORS = 20

Kind = Literal["transactions", "payments", "companies", "holdings"]


class TableError(ValueError):
    """A problem with the whole file; the text is shown to the person."""


@dataclass(frozen=True)
class Column:
    name: str
    title: str  # heading in the template
    required: bool
    aliases: tuple[str, ...]


def _c(name: str, title: str, required: bool, *aliases: str) -> Column:
    return Column(name, title, required, (title, name, *aliases))


KINDS: dict[Kind, tuple[str, tuple[Column, ...]]] = {
    "transactions": (
        "银行流水",
        (
            _c("tx_id", "交易编号", False, "流水号", "参考号", "transaction id", "id"),
            _c("account_id", "账户号", True, "账号", "本方账号", "account"),
            _c("account_name", "账户名", False, "户名", "本方户名"),
            _c("counterparty", "对手方", True, "对方户名", "交易对手", "对方名称"),
            _c("direction", "方向", True, "收支", "借贷", "type"),
            _c("amount", "金额", True, "交易金额"),
            _c("currency", "币种", True, "货币", "ccy"),
            _c("timestamp", "时间", True, "交易时间", "日期时间", "date", "datetime"),
            _c("memo", "备注", False, "摘要", "附言", "用途", "description"),
        ),
    ),
    "payments": (
        "付款指令",
        (
            _c("payment_id", "付款编号", False, "指令编号", "payment id", "id"),
            _c("payer", "付款方", True, "付款人", "付款单位"),
            _c("payee", "收款方", True, "收款人", "供应商", "收款单位", "beneficiary"),
            _c("payee_account", "收款账户", True, "收款账号", "beneficiary account"),
            _c("amount", "金额", True, "付款金额"),
            _c("currency", "币种", True, "货币", "ccy"),
            _c("submitted_at", "提交时间", True, "时间", "付款时间", "日期", "date"),
            _c("status", "状态", False, "执行状态"),
            _c("memo", "备注", False, "附言", "用途", "摘要", "description"),
        ),
    ),
    "companies": (
        "监测公司",
        (
            _c("symbol", "股票代码", True, "代码", "ticker", "证券代码"),
            _c("name", "公司名", False, "名称", "公司", "客户名称", "company"),
            _c("note", "备注", False, "说明", "授信", "关系"),
        ),
    ),
    "holdings": (
        "持仓",
        (
            _c("symbol", "股票代码", True, "代码", "ticker", "证券代码"),
            _c("shares", "股数", True, "数量", "持仓数量", "持股数", "quantity"),
            _c("name", "公司名", False, "名称", "证券名称"),
        ),
    ),
}
_IN = {"in", "credit", "c", "转入", "收入", "收", "入", "贷", "入账"}
_OUT = {"out", "debit", "d", "转出", "支出", "付", "出", "借", "出账", "付款"}
_DONE = {"已执行", "已付款", "已付", "完成", "已完成", "executed", "paid", "done"}
_WAITING = {"", "待执行", "待付款", "待付", "待处理", "waiting", "pending"}
_SYMBOL = re.compile(r"[A-Z0-9.\-^]{1,12}")
_EXAMPLES: dict[Kind, list[list[str]]] = {
    "transactions": [
        ["T001", "ACC-01", "示例公司", "示例供应商", "转出", "8500", "USD"]
        + ["2026-12-30 09:15", "货款"]
    ],
    "payments": [
        ["P001", "示例公司", "示例供应商", "012-345678", "82000", "HKD"]
        + ["2026-11-10 10:20", "已执行", "10 月货款"],
        ["P002", "示例公司", "示例供应商", "391-404900", "468000", "HKD"]
        + ["2026-12-30 17:50", "待执行", "账户已更换"],
    ],
    "companies": [["NKE", "耐克", "示例"]],
    "holdings": [["NVDA", "100", "英伟达"]],
}


@dataclass
class Table:
    kind: Kind
    rows: list[dict[str, Any]] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    skipped: int = 0  # rows with an error, also beyond MAX_ERRORS
    ignored_columns: list[str] = field(default_factory=list)


def template(kind: Kind) -> str:
    """A CSV with the headings and an example. The BOM makes Excel read it as UTF-8."""
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow([c.title for c in KINDS[kind][1]])
    writer.writerows(_EXAMPLES[kind])
    return "\ufeff" + out.getvalue()


def _csv_rows(data: bytes) -> list[list[Any]]:
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise TableError("看不懂这个文件的编码，请另存为 UTF-8 的 CSV 再试")
    first = text.split("\n", 1)[0]
    delimiter = max(",;\t", key=first.count)
    try:
        return [
            list(r)
            for r, _ in zip(
                csv.reader(io.StringIO(text), delimiter=delimiter),
                range(MAX_ROWS + 2),
            )
        ]
    except csv.Error as e:
        raise TableError("CSV 格式有问题，请用 Excel 重新另存一次") from e


def _xlsx_rows(data: bytes) -> list[list[Any]]:
    from openpyxl import load_workbook

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if sum(i.file_size for i in z.infolist()) > MAX_UNPACKED:
                raise TableError("文件解压后太大，请只保留需要的表")
        book = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        try:
            sheet = book.worksheets[0]
            return [
                list(r) for r in sheet.iter_rows(max_row=MAX_ROWS + 2, values_only=True)
            ]
        finally:
            book.close()
    except TableError:
        raise
    except Exception as e:
        raise TableError("打不开这个 Excel 文件，请另存为 .xlsx 或 CSV 再试") from e


def _plain(text: Any) -> str:
    return re.sub(r"[\s_（(].*$|\*", "", str(text or "").strip()).casefold()


def _match(headings: list[Any], kind: Kind) -> dict[str, int]:
    """Field -> column index."""
    names = [str(h or "").strip().casefold() for h in headings]
    short = [_plain(h) for h in headings]
    found: dict[str, int] = {}
    for column in KINDS[kind][1]:
        for alias in column.aliases:
            a = alias.casefold()
            hit = next(
                (
                    i
                    for i, (n, s) in enumerate(zip(names, short))
                    if i not in found.values() and a in (n, s, n.replace(" ", "_"))
                ),
                None,
            )
            if hit is not None:
                found[column.name] = hit
                break
    return found


def _guess(headings: list[Any]) -> Kind:
    """The kind whose required columns are all there; the one with most matches wins."""
    best: tuple[int, Kind] | None = None
    for kind, (_, columns) in KINDS.items():
        found = _match(headings, kind)
        if all(c.name in found for c in columns if c.required):
            best = max(best or (0, kind), (len(found), kind), key=lambda x: x[0])
    if best is None:
        raise TableError("认不出这是什么表。请先选择类型，或下载模板对照列名")
    return best[1]


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))  # Excel stores account numbers as 12345.0
    return str(value).strip()


def _number(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("金额或数量不是数字")
    if isinstance(value, (int, float)):
        return float(value)
    text = re.sub(r"[,\s，$¥￥]|HK\$|US\$", "", _text(value))
    if re.fullmatch(r"\(.+\)", text):  # accounting style for negative
        text = "-" + text[1:-1]
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"“{_text(value)[:20]}”不是数字") from None


def _when(value: Any, need_time: bool) -> str:
    """ISO time. Without a zone it is Hong Kong time."""
    found: datetime | None = None
    if isinstance(value, datetime):
        found = value
    elif isinstance(value, date):
        found = datetime.combine(value, time())
    else:
        text = _text(value).replace("/", "-").replace("年", "-").replace("月", "-")
        text = text.replace("日", " ").strip()
        for pattern in (None, "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                found = (
                    datetime.fromisoformat(text)
                    if pattern is None
                    else datetime.strptime(text, pattern)
                )
                break
            except ValueError:
                continue
        if found is None:
            raise ValueError(
                f"看不懂时间“{_text(value)[:25]}”，请写成 2026-12-30 09:15"
            )
        if need_time and ":" not in text:
            raise ValueError("缺少具体时间，只有日期不能判断深夜或短时间内的交易")
    if found.tzinfo is None:
        found = found.replace(tzinfo=HK)
    return found.astimezone(HK).isoformat(timespec="seconds")


def _currency(value: Any) -> str:
    text = _text(value).upper()
    text = {
        "港元": "HKD",
        "港币": "HKD",
        "美元": "USD",
        "人民币": "CNY",
        "RMB": "CNY",
    }.get(text, text)
    if text not in _UNITS_PER_USD:
        raise ValueError(f"不支持的币种“{text[:10]}”，可用 {'、'.join(_UNITS_PER_USD)}")
    return text


def _transaction(get: Callable[[str], Any], line: int, tag: str) -> dict[str, Any]:
    amount = _number(get("amount"))
    way = _text(get("direction")).casefold()
    if way not in _IN | _OUT:
        raise ValueError(f"看不懂方向“{way[:10]}”，请写转入或转出")
    tx = BankTransaction.model_validate(
        {
            "tx_id": _text(get("tx_id")) or f"{tag}-{line}",
            "account_id": _text(get("account_id")),
            "account_name": _text(get("account_name")) or _text(get("account_id")),
            "counterparty": _text(get("counterparty")),
            "direction": "in" if way in _IN else "out",
            "amount": abs(amount),
            "currency": _currency(get("currency")),
            "timestamp": _when(get("timestamp"), need_time=True),
            "channel": "OTHER",
            "memo": _text(get("memo"))[:500],
            "is_simulated": False,
        }
    )
    return tx.model_dump(mode="json")


def _payment(get: Callable[[str], Any], line: int, tag: str) -> dict[str, Any]:
    status = _text(get("status")).casefold()
    if status not in _DONE | _WAITING:
        raise ValueError(f"看不懂状态“{status[:10]}”，请写已执行或待执行")
    currency = _currency(get("currency"))
    hkd = _number(get("amount")) / _UNITS_PER_USD[currency] * _UNITS_PER_USD["HKD"]
    payment = Payment.model_validate(
        {
            "payment_id": _text(get("payment_id")) or f"{tag}-{line}",
            "payer": _text(get("payer")),
            "payee": _text(get("payee")),
            "payee_account": _text(get("payee_account")),
            "amount_hkd": round(hkd, 2),
            "submitted_at": _when(get("submitted_at"), need_time=False),
            "memo": _text(get("memo"))[:500],
        }
    )
    return {**payment.model_dump(mode="json"), "executed": status in _DONE}


def _symbol(value: Any) -> str:
    text = _text(value).upper()
    if not _SYMBOL.fullmatch(text):
        raise ValueError(f"“{text[:20]}”不是股票代码")
    return text


def _company(get: Callable[[str], Any], line: int, tag: str) -> dict[str, Any]:
    symbol = _symbol(get("symbol"))
    return {
        "symbol": symbol,
        "name": _text(get("name"))[:80] or symbol,
        "note": _text(get("note"))[:200],
    }


def _holding(get: Callable[[str], Any], line: int, tag: str) -> dict[str, Any]:
    shares = _number(get("shares"))
    if not 0 < shares < 1e12:
        raise ValueError("股数要大于 0")
    return {
        "symbol": _symbol(get("symbol")),
        "shares": shares,
        "name": _text(get("name"))[:80],
    }


_READ: dict[Kind, Callable[[Callable[[str], Any], int, str], dict[str, Any]]] = {
    "transactions": _transaction,
    "payments": _payment,
    "companies": _company,
    "holdings": _holding,
}
_ID = {
    "transactions": "tx_id",
    "payments": "payment_id",
    "companies": "symbol",
    "holdings": "symbol",
}


def _why(error: Exception) -> str:
    """pydantic wraps the reason; missing fields get a plain sentence."""
    problems = getattr(error, "errors", None)
    if not callable(problems):
        return str(error)[:120]
    first = problems()[0]  # type: ignore[index]
    name = str((first.get("loc") or ("",))[0])
    titles = {c.name: c.title for _, cs in KINDS.values() for c in cs}
    titles["amount_hkd"] = titles["amount"]
    if name in titles:
        return f"“{titles[name]}”没有填写或不正确"
    return str(first.get("msg", "这一行读不懂")).removeprefix("Value error, ")[:120]


def read_table(filename: str, data: bytes, kind: Kind | None = None) -> Table:
    if len(data) > MAX_BYTES:
        raise TableError(f"文件超过 {MAX_BYTES // 1_000_000} MB")
    name = filename.casefold()
    if name.endswith(".xlsx"):
        rows = _xlsx_rows(data)
    elif name.endswith((".csv", ".txt")):
        rows = _csv_rows(data)
    else:
        raise TableError("只支持 .xlsx 和 .csv 文件")
    numbered = [(n, r) for n, r in enumerate(rows, 1) if any(_text(cell) for cell in r)]
    if len(numbered) < 2:
        raise TableError("文件里没有数据，第一行要是列名")
    if len(numbered) - 1 > MAX_ROWS:
        raise TableError(f"一次最多导入 {MAX_ROWS} 行，请分开导入")
    headings = numbered[0][1]
    kind = kind or _guess(headings)
    columns = _match(headings, kind)
    missing = [c.title for c in KINDS[kind][1] if c.required and c.name not in columns]
    if missing:
        raise TableError(f"缺少这些列：{'、'.join(missing)}")
    table = Table(
        kind,
        ignored_columns=[
            _text(h)
            for i, h in enumerate(headings)
            if _text(h) and i not in columns.values()
        ],
    )
    tag = "R" + uuid.uuid4().hex[:6]
    seen: set[str] = set()
    body = numbered[1:]
    if kind == "transactions":
        # Excel keeps a bare date as midnight; that would look like night-time transfers.
        times = [
            r[columns["timestamp"]] for _, r in body if len(r) > columns["timestamp"]
        ]
        if times and all(
            isinstance(t, (date, datetime))
            and (not isinstance(t, datetime) or t.time() == time())
            for t in times
        ):
            raise TableError("时间这一列只有日期，没有几点几分，不能判断交易是否可疑")
    for line, row in body:

        def get(column: str, row: list[Any] = row) -> Any:
            i = columns.get(column)
            return row[i] if i is not None and i < len(row) else None

        try:
            value = _READ[kind](get, line, tag)
            key = str(value[_ID[kind]])
            if key in seen:
                raise ValueError(f"“{key[:30]}”重复出现，只保留第一行")
            seen.add(key)
            table.rows.append(value)
        except ValueError as e:
            table.skipped += 1
            if len(table.errors) < MAX_ERRORS:
                table.errors.append({"line": line, "text": _why(e)})
    if not table.rows:
        raise TableError(
            f"没有一行能用。第 {table.errors[0]['line']} 行：{table.errors[0]['text']}"
        )
    return table


class ImportStore:
    """One more table in the database of the sentinel."""

    def __init__(self, owner: str) -> None:
        self.owner = owner
        self.db = SentinelStore(owner=owner)
        self.db._exec(
            "CREATE TABLE IF NOT EXISTS imports (id TEXT PRIMARY KEY, owner TEXT NOT NULL, "
            "kind TEXT NOT NULL, filename TEXT NOT NULL, created_at TEXT NOT NULL, "
            "rows TEXT NOT NULL)"
        )

    def add(self, kind: Kind, filename: str, rows: list[dict[str, Any]]) -> str:
        import_id = uuid.uuid4().hex[:16]
        cur = self.db._exec(
            "INSERT INTO imports SELECT ?, ?, ?, ?, ?, ? "
            "WHERE (SELECT COUNT(*) FROM imports WHERE owner = ?) < ?",
            (
                import_id,
                self.owner,
                kind,
                filename[:120],
                datetime.now(HK).isoformat(timespec="seconds"),
                json.dumps(rows, ensure_ascii=False),
                self.owner,
                MAX_FILES,
            ),
        )
        if not cur.rowcount:
            raise TableError(f"最多保留 {MAX_FILES} 份文件，请先删除不用的")
        return import_id

    def files(self) -> list[dict[str, Any]]:
        rows = self.db._query(
            "SELECT id, kind, filename, created_at, json_array_length(rows) AS count "
            "FROM imports WHERE owner = ? ORDER BY created_at DESC, id",
            (self.owner,),
        )
        return [dict(r) for r in rows]

    def remove(self, import_id: str) -> bool:
        cur = self.db._exec(
            "DELETE FROM imports WHERE owner = ? AND id = ?", (self.owner, import_id)
        )
        return bool(cur.rowcount)

    def rows(self, kind: Kind) -> list[dict[str, Any]]:
        """All files of one kind; a number that comes twice counts once, the newest file wins."""
        found: dict[str, dict[str, Any]] = {}
        for r in self.db._query(
            "SELECT rows FROM imports WHERE owner = ? AND kind = ? "
            "ORDER BY created_at DESC, id",
            (self.owner, kind),
        ):
            for row in json.loads(r["rows"]):
                found.setdefault(str(row[_ID[kind]]), row)
        return list(found.values())


def owners_with_companies() -> list[str]:
    db = ImportStore("").db
    return [
        r["owner"]
        for r in db._query(
            "SELECT DISTINCT owner FROM imports WHERE kind = 'companies'"
        )
    ]
