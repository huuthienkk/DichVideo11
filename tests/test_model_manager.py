import pytest
from pipeline.model_manager import ModelManager


class DummyModel:
    def __init__(self, name: str):
        self.name = name
        self.closed = False

    def close(self):
        self.closed = True


def test_model_manager_loading_and_unloading():
    manager = ModelManager()

    assert manager.get_active_model_id() is None

    # Load Model A
    model_a = manager.load_model("model_a", lambda: DummyModel("A"))
    assert manager.get_active_model_id() == "model_a"
    assert model_a.name == "A"
    assert not model_a.closed

    # Reload Model A (should reuse and not reload/close)
    model_a_again = manager.load_model("model_a", lambda: DummyModel("A_new"))
    assert model_a_again is model_a
    assert manager.get_active_model_id() == "model_a"
    assert not model_a.closed

    # Load Model B (should unload Model A)
    model_b = manager.load_model("model_b", lambda: DummyModel("B"))
    assert manager.get_active_model_id() == "model_b"
    assert model_b.name == "B"
    # Verify Model A was closed
    assert model_a.closed

    # Unload active model (Model B)
    manager.unload_active_model()
    assert manager.get_active_model_id() is None
    assert model_b.closed


def test_model_manager_execute():
    manager = ModelManager()

    called = []
    def loader():
        called.append("load")
        return DummyModel("C")

    def task(model):
        called.append("run")
        return model.name

    result = manager.execute_with_model("model_c", loader, task)
    assert result == "C"
    assert called == ["load", "run"]
    assert manager.get_active_model_id() == "model_c"

    manager.unload_active_model()
    assert manager.get_active_model_id() is None
