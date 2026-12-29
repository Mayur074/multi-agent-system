import inspect

import mas
import mas.llm
import mas.retry
import mas.tools
import mas.tracing


def test_all_is_sorted_and_resolvable():
    for mod in (mas, mas.llm, mas.tools, mas.tracing):
        assert list(mod.__all__) == sorted(mod.__all__), mod.__name__
        for name in mod.__all__:
            assert hasattr(mod, name), f"{mod.__name__}.{name}"


def test_exported_callables_have_own_docstrings():
    for mod in (mas, mas.llm, mas.tools, mas.tracing):
        for name in mod.__all__:
            obj = getattr(mod, name)
            if inspect.isclass(obj) and obj.__module__.startswith("mas"):
                assert obj.__dict__.get("__doc__"), f"{mod.__name__}.{name} has no docstring"
            elif inspect.isfunction(obj):
                assert obj.__doc__, f"{mod.__name__}.{name} has no docstring"


def test_py_typed_ships():
    from importlib.resources import files

    assert files("mas").joinpath("py.typed").is_file()
