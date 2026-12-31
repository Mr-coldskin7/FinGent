"""Check payment instructions before they are executed. All data here is simulated.

Suspicious transactions (`Sentinel/suspicious_tx.py`) look at money that has already moved.
This looks at an instruction that is still waiting: a flagged one is held until a person has
checked it. The rules compare it only with payments made before it was submitted.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from statistics import median
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

HK = ZoneInfo("Asia/Hong_Kong")
SOURCE_NAME = "付款指令检查（模拟数据）"
IMPORT_SOURCE = "付款指令检查（导入的数据）"
DISCLAIMER = "以下付款指令、公司和账号全部为模拟数据，不涉及真实客户或真实付款。"

Word = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=30)
]


class PaymentRules(BaseModel):
    """Every account can set its own. The defaults are examples, not calibrated."""

    model_config = ConfigDict(extra="forbid")

    new_payee_amount_hkd: float = Field(default=500_000, gt=0, allow_inf_nan=False)
    outlier_multiple: float = Field(default=5, gt=1, le=1000, allow_inf_nan=False)
    outlier_min_history: int = Field(default=3, ge=1, le=100)
    duplicate_hours: float = Field(default=24, gt=0, le=8760, allow_inf_nan=False)
    # Wording typical of payment fraud. It only supports another finding, never flags alone.
    pressure_words: list[Word] = Field(
        default=[
            "紧急",
            "立即",
            "保密",
            "勿致电",
            "不要联系",
            "urgent",
            "confidential",
        ],
        max_length=50,
    )


RuleCode = Literal[
    "account_changed", "new_payee_large", "amount_outlier", "possible_duplicate"
]
RULE_NAMES: dict[RuleCode, str] = {
    "account_changed": "收款账户变更",
    "new_payee_large": "首次收款且金额大",
    "amount_outlier": "金额远超往常",
    "possible_duplicate": "疑似重复付款",
}


def describe_rules(rules: PaymentRules) -> dict[RuleCode, str]:
    return {
        "account_changed": "同一收款方以前收过款，这次换成了从没用过的账户。",
        "new_payee_large": "以前没有付过款的收款方，"
        f"单笔达到 HK${rules.new_payee_amount_hkd:,.0f}。",
        "amount_outlier": f"金额达到该收款方以往付款中位数的 {rules.outlier_multiple:g} 倍，"
        f"至少有 {rules.outlier_min_history} 笔历史才判断。",
        "possible_duplicate": f"{rules.duplicate_hours:g} 小时内向同一账户提交过同样金额。",
    }


_CHECKS: dict[RuleCode, str] = {
    "account_changed": "用以前留存的电话联系收款方，确认是否更换了收款账户，不要用指令里的联系方式",
    "new_payee_large": "核对合同、发票和收款方的开户资料",
    "amount_outlier": "向申请部门确认这次金额为什么比以往高",
    "possible_duplicate": "核对发票号，确认不是同一笔账单付了两次",
}


class Payment(BaseModel):
    payment_id: str = Field(min_length=1, max_length=64)
    payer: str = Field(min_length=1, max_length=128)
    payee: str = Field(min_length=1, max_length=128)
    payee_account: str = Field(min_length=1, max_length=64)
    amount_hkd: float = Field(gt=0, allow_inf_nan=False)
    submitted_at: AwareDatetime
    memo: str = Field(default="", max_length=500)


class Finding(BaseModel):
    rule_code: RuleCode
    label: str
    detail: str
    related_ids: list[str] = Field(default_factory=list)


class PaymentCheck(BaseModel):
    payment: Payment
    findings: list[Finding] = Field(default_factory=list)
    pressure_words: list[str] = Field(default_factory=list)
    risk_level: Literal["HIGH", "MEDIUM", "LOW"] = "LOW"
    # The earlier payments that the findings refer to
    related: list[Payment] = Field(default_factory=list)

    @property
    def held(self) -> bool:
        return bool(self.findings)


def _key(text: str) -> str:
    return "".join(text.split()).casefold()


def _money(value: float) -> str:
    return f"HK${value:,.0f}"


def check_payment(
    payment: Payment, others: list[Payment], rules: PaymentRules | None = None
) -> PaymentCheck:
    """`others`: executed or submitted payments; later ones and the payment itself are ignored."""
    rules = rules or PaymentRules()
    earlier = [
        p
        for p in others
        if p.payment_id != payment.payment_id
        and p.submitted_at <= payment.submitted_at
        and _key(p.payer) == _key(payment.payer)
    ]
    account = _key(payment.payee_account)
    same_payee = [p for p in earlier if _key(p.payee) == _key(payment.payee)]
    same_account = [p for p in earlier if _key(p.payee_account) == account]
    found: list[Finding] = []

    def add(code: RuleCode, detail: str, related: list[Payment]) -> None:
        found.append(
            Finding(
                rule_code=code,
                label=RULE_NAMES[code],
                detail=detail,
                related_ids=[p.payment_id for p in related],
            )
        )

    if same_payee and account not in {_key(p.payee_account) for p in same_payee}:
        last = max(same_payee, key=lambda p: p.submitted_at)
        add(
            "account_changed",
            f"以前付到尾号 {last.payee_account[-4:]}，这次是尾号 {payment.payee_account[-4:]}",
            [last],
        )
    if (
        not same_payee
        and not same_account
        and payment.amount_hkd >= rules.new_payee_amount_hkd
    ):
        add(
            "new_payee_large",
            f"以前没有向该收款方付过款，本次 {_money(payment.amount_hkd)}",
            [],
        )
    if len(same_payee) >= rules.outlier_min_history:
        usual = median(p.amount_hkd for p in same_payee)
        if payment.amount_hkd >= usual * rules.outlier_multiple:
            add(
                "amount_outlier",
                f"以往 {len(same_payee)} 笔的中位数是 {_money(usual)}，"
                f"本次是它的 {payment.amount_hkd / usual:.1f} 倍",
                same_payee,
            )
    repeated = [
        p
        for p in same_account
        if p.amount_hkd == payment.amount_hkd
        and payment.submitted_at - p.submitted_at
        <= timedelta(hours=rules.duplicate_hours)
    ]
    if repeated:
        add(
            "possible_duplicate",
            f"{rules.duplicate_hours:g} 小时内已向同一账户提交过 {_money(payment.amount_hkd)}",
            repeated,
        )

    memo = payment.memo.casefold()
    words = [w for w in rules.pressure_words if w.casefold() in memo] if found else []
    changed = any(f.rule_code == "account_changed" for f in found)
    level = "LOW"
    if found:
        level = "HIGH" if changed or len(found) > 1 or words else "MEDIUM"
    cited = {i for f in found for i in f.related_ids}
    return PaymentCheck(
        payment=payment,
        findings=found,
        pressure_words=words,
        risk_level=level,
        related=[p for p in earlier if p.payment_id in cited],
    )


def to_event(
    check: PaymentCheck,
    detected_at: datetime | None = None,
    *,
    imported: bool = False,
) -> dict[str, Any]:
    """The team's Event contract; shares the simulated-transaction type with the AML cases."""
    p = check.payment
    submitted = p.submitted_at.astimezone(HK)
    seed = p.payment_id
    if imported:  # a changed row is a new instruction
        ids = "|".join(i for f in check.findings for i in f.related_ids)
        seed = f"import|{p.model_dump_json()}|{ids}"
    digest = hashlib.sha256(seed.encode()).hexdigest()[:12]
    labels = "、".join(f.label for f in check.findings)
    details = "；".join(f"{f.label}：{f.detail}" for f in check.findings)
    pressure = (
        f"备注里有催促或要求保密的用语（{'、'.join(check.pressure_words)}）。"
        if check.pressure_words
        else ""
    )
    return {
        "event_id": f"evt_{submitted:%Y%m%d}_payment_{digest}",
        "event_type": "suspicious_transaction",
        "symbol": None,
        "related_symbols": [],
        "occurred_at": submitted.isoformat(timespec="seconds"),
        "detected_at": (detected_at or submitted)
        .astimezone(HK)
        .isoformat(timespec="seconds"),
        "title": f"付款指令待核实：{p.payee} {_money(p.amount_hkd)}，{labels}",
        "summary": f"{p.payer} 向 {p.payee} 付款 {_money(p.amount_hkd)}，尚未执行。"
        f"{details}。{pressure}",
        "source_name": IMPORT_SOURCE if imported else SOURCE_NAME,
        "source_url": "",
        "raw_data": {
            "is_simulated": not imported,
            "imported": imported,
            "kind": "payment_instruction",
            "source_id": "payment_check",
            "region": "HK",
            "risk_level": check.risk_level,
            "payment": p.model_dump(mode="json"),
            "findings": [f.model_dump() for f in check.findings],
            "matched_transactions": [r.model_dump(mode="json") for r in check.related],
            "pressure_words": check.pressure_words,
            "matched_tx_ids": list(
                dict.fromkeys(
                    [p.payment_id, *(i for f in check.findings for i in f.related_ids)]
                )
            ),
            "triggers": [f"payment_{f.rule_code}" for f in check.findings],
            "human_confirm_items": [
                {
                    "id": f"hc_{f.rule_code}",
                    "reason_type": "high_risk",
                    "text": _CHECKS[f.rule_code],
                }
                for f in check.findings
            ],
            "action_recommendations": [
                "先暂缓执行，核实完成后再决定放行或拒绝",
                *(_CHECKS[f.rule_code] for f in check.findings),
            ],
            "trading_day": submitted.date().isoformat(),
        },
    }


def _p(
    number: int, payee: str, account: str, amount: float, when: str, memo: str = ""
) -> Payment:
    return Payment.model_validate(
        {
            "payment_id": f"SIM-PAY-{number}",
            "payer": "模拟付款企业·海港贸易",
            "payee": payee,
            "payee_account": account,
            "amount_hkd": amount,
            "submitted_at": f"{when}:00+08:00",
            "memo": memo,
        }
    )


def simulated_payments() -> tuple[list[Payment], list[Payment]]:
    """(already executed, waiting for execution)"""
    paper, freight, power = (
        "模拟供应商·启明纸业",
        "模拟物流·远航货运",
        "模拟公用事业·港岛电力",
    )
    executed = [
        _p(1001, paper, "SIM-012-88810001", 82_000, "2026-10-12T10:20", "9 月货款"),
        _p(1002, paper, "SIM-012-88810001", 79_500, "2026-11-11T11:05", "10 月货款"),
        _p(1003, paper, "SIM-012-88810001", 86_300, "2026-12-10T10:40", "11 月货款"),
        _p(1004, freight, "SIM-024-55520002", 41_000, "2026-10-20T15:10", "运费"),
        _p(1005, freight, "SIM-024-55520002", 38_600, "2026-11-19T14:30", "运费"),
        _p(1006, freight, "SIM-024-55520002", 43_200, "2026-12-18T16:00", "运费"),
        _p(1007, power, "SIM-003-77730003", 12_400, "2026-12-29T09:30", "12 月电费"),
    ]
    waiting = [
        _p(
            2001,
            paper,
            "SIM-391-40490017",
            468_000,
            "2026-12-30T17:52",
            "账户已更换，请紧急处理，勿致电原联系人",
        ),
        _p(
            2002,
            "模拟离岸贸易商丙",
            "SIM-388-60660021",
            880_000,
            "2026-12-30T15:20",
            "咨询费",
        ),
        _p(2003, power, "SIM-003-77730003", 12_400, "2026-12-30T09:10", "12 月电费"),
        _p(2004, freight, "SIM-024-55520002", 44_100, "2026-12-30T11:30", "运费"),
    ]
    return executed, waiting


def check_waiting(
    executed: list[Payment],
    waiting: list[Payment],
    rules: PaymentRules | None = None,
) -> list[PaymentCheck]:
    return [check_payment(p, [*executed, *waiting], rules) for p in waiting]


def simulated_events(rules: PaymentRules | None = None) -> list[dict[str, Any]]:
    checks = check_waiting(*simulated_payments(), rules)
    return [to_event(c) for c in checks if c.held]
