"""模型设置：thinking 开关。"""

from LLM.agentic.model import model_settings


def test_thinking_can_be_disabled_for_deepseek():
    s = model_settings("deepseek-v4.1-flash", 0.5, thinking=False)
    assert (
        s.get("extra_body") == {"thinking": {"type": "disabled"}}
        and s.get("temperature") == 0.5
    )


def test_thinking_can_be_enabled():
    assert "extra_body" not in model_settings("deepseek-v4.1-flash", 0.5, thinking=True)


def test_other_models_are_not_sent_the_deepseek_field():
    assert "extra_body" not in model_settings("gpt-4o", 0.5, thinking=False)


def test_thinking_is_on_by_default():
    from config import Settings

    assert Settings.model_fields["agentic_thinking"].default is True


def test_default_comes_from_settings(monkeypatch):
    from config import get_settings

    monkeypatch.setattr(get_settings(), "agentic_thinking", True)
    assert "extra_body" not in model_settings("deepseek-v4.1-flash", 0.5)
    monkeypatch.setattr(get_settings(), "agentic_thinking", False)
    assert "extra_body" in model_settings("deepseek-v4.1-flash", 0.5)
