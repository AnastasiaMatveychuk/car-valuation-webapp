from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_assessment_form_has_status_message_and_file_description() -> None:
    template = (PROJECT_ROOT / "app" / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'aria-live="polite"' in template
    assert 'for="image-input"' in template
    assert 'aria-describedby="image-hint form-status"' in template


def test_styles_define_keyboard_focus_indicator() -> None:
    stylesheet = (PROJECT_ROOT / "app" / "static" / "css" / "style.css").read_text(encoding="utf-8")
    assert ":focus-visible" in stylesheet
    assert "outline:" in stylesheet
