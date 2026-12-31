"""Payment instructions are checked before execution, against earlier payments only."""

import pytest

from Sentinel.payments import (
    Payment,
    check_payment,
    check_waiting,
    simulated_events,
    simulated_payments,
)
from Sentinel.schemas import Event


def pay(number, *, payee="A", account="acc-1", amount=100.0, day=10, hour=10, **extra):
    return Payment.model_validate(
        {
            "payment_id": str(number),
            "payer": "me",
            "payee": payee,
            "payee_account": account,
            "amount_hkd": amount,
            "submitted_at": f"2026-12-{day:02d}T{hour:02d}:00:00+08:00",
            **extra,
        }
    )


HISTORY = [pay(1, day=1), pay(2, day=2), pay(3, day=3)]


def codes(check):
    return [f.rule_code for f in check.findings]


def test_a_usual_payment_is_not_held():
    check = check_payment(pay(9, amount=120), HISTORY)
    assert not check.held and check.risk_level == "LOW"


def test_a_changed_account_is_high_risk_on_its_own():
    check = check_payment(pay(9, account="acc-2"), HISTORY)
    assert codes(check) == ["account_changed"] and check.risk_level == "HIGH"
    assert check.findings[0].related_ids == ["3"]


def test_spacing_and_case_do_not_make_a_new_account():
    assert not check_payment(pay(9, payee=" a", account="ACC -1"), HISTORY).held


@pytest.mark.parametrize("amount,held", [(499_999, False), (500_000, True)])
def test_only_large_first_payments_are_held(amount, held):
    check = check_payment(pay(9, payee="new", account="n", amount=amount), HISTORY)
    assert check.held is held
    assert check.risk_level == ("MEDIUM" if held else "LOW")


@pytest.mark.parametrize("amount,held", [(499, False), (500, True)])
def test_amount_is_compared_with_the_usual_one(amount, held):
    assert check_payment(pay(9, amount=amount), HISTORY).held is held
    assert not check_payment(pay(9, amount=amount), HISTORY[:2]).held


def test_the_same_amount_within_a_day_may_be_a_duplicate():
    first = pay(8, day=9, hour=10)
    assert codes(check_payment(pay(9, day=10, hour=10), [first])) == [
        "possible_duplicate"
    ]
    assert not check_payment(pay(9, day=10, hour=11), [first]).held


def test_pressure_words_raise_a_finding_but_never_make_one():
    calm = check_payment(pay(9, memo="紧急，请保密"), HISTORY)
    assert not calm.held and calm.pressure_words == []
    pushed = check_payment(pay(9, amount=500, memo="URGENT 保密"), HISTORY)
    assert pushed.risk_level == "HIGH"
    assert set(pushed.pressure_words) == {"urgent", "保密"}


def test_later_payments_and_other_payers_are_not_used():
    later = [pay(20 + i, account="acc-9", day=20 + i) for i in range(3)]
    stranger = pay(30, payee="new", account="n", day=1, payer="someone else")
    check = check_payment(
        pay(9, payee="new", account="n", amount=600_000), [*later, stranger]
    )
    assert codes(check) == ["new_payee_large"]


def test_simulated_payments_cover_held_and_released():
    checks = {c.payment.payment_id: c for c in check_waiting(*simulated_payments())}
    assert codes(checks["SIM-PAY-2001"]) == ["account_changed", "amount_outlier"]
    assert codes(checks["SIM-PAY-2002"]) == ["new_payee_large"]
    assert codes(checks["SIM-PAY-2003"]) == ["possible_duplicate"]
    assert not checks["SIM-PAY-2004"].held


def test_events_follow_the_contract_and_are_marked_simulated():
    events = [Event.model_validate(e) for e in simulated_events()]
    assert len({e.event_id for e in events}) == 3
    for e in events:
        assert e.raw_data["is_simulated"] is True
        assert e.raw_data["kind"] == "payment_instruction"
        assert len(e.raw_data["human_confirm_items"]) == len(e.raw_data["findings"])
        assert "尚未执行" in e.summary
