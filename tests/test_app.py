from streamlit.testing.v1 import AppTest


def test_demo_train_and_language():
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    assert not app.exception
    app.sidebar.button[0].click().run(timeout=30)
    assert not app.exception
    assert len(app.metric) == 4
    app.sidebar.selectbox[0].select("Español").run(timeout=30)
    assert not app.exception
    assert "Clasificador" in app.title[0].value


def test_prediction_history_and_isolation():
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    app.sidebar.button[0].click().run(timeout=30)
    app.text_area[0].set_value("A journey to the moon")
    next(button for button in app.button if button.label == "Classify").click().run(
        timeout=30
    )
    assert not app.exception
    assert app.success
    assert any(button.label == "Clear history" for button in app.button)
    second = AppTest.from_file("../app.py", default_timeout=30).run()
    assert not second.success
    next(
        button for button in app.button if button.label == "Clear history"
    ).click().run(timeout=30)
    assert not app.success


def test_empty_prediction_is_rejected():
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    app.sidebar.button[0].click().run(timeout=30)
    next(button for button in app.button if button.label == "Classify").click().run(
        timeout=30
    )
    assert any("nonempty" in warning.value for warning in app.warning)
