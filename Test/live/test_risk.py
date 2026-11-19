from Quant.params import QuantParams
from Quant.risk import apply_risk

P = QuantParams()


def test_vol_target_caps_position():
    r = apply_risk(1.0, 0.5, 0, 0, P)
    assert r.position == 0.5 and "vol_target" in r.caps and r.rebalance is True


def test_soft_drawdown_halves():
    r = apply_risk(1.0, 0.2, -0.12, 0, P)
    assert r.position == 0.5 and "dd_soft" in r.caps


def test_hard_drawdown_caps_at_point_one():
    r = apply_risk(1.0, 0.2, -0.16, 0, P)
    assert abs(r.position - 0.1) < 1e-12 and "dd_hard" in r.caps


def test_small_change_does_not_rebalance():
    r = apply_risk(0.53, 0.1, 0, 0.5, P)
    assert r.position == 0.5 and r.rebalance is False


def test_unknown_vol_is_recorded():
    for v in (None, float("nan"), 0.0):
        r = apply_risk(0.8, v, 0, 0, P)
        assert "vol_unknown" in r.caps and r.position == 0.8


def test_target_is_clipped():
    assert apply_risk(1.7, 0.1, 0, 0, P).position == 1.0
    assert apply_risk(-0.3, 0.1, 0, 0.5, P).position == 0.0
