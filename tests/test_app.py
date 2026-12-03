import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


@pytest.mark.parametrize("choice", [0, 1, 2])
def test_every_preset_renders_without_errors(choice):
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    at.selectbox[0].select_index(choice).run()
    assert not at.exception
    assert not at.error
    assert len(at.metric) >= 3
