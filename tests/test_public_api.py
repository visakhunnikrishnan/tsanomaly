import tsanomaly as tsa


def test_top_level_all_resolves():
    for name in tsa.__all__:
        assert getattr(tsa, name, None) is not None, name


def test_documented_imports_resolve():
    from tsanomaly.eval import SynthSpec, generate, range_prf
    from tsanomaly.explain import Explanation
    from tsanomaly.sinks import CallbackSink, LogSink
    from tsanomaly.storage import MemoryStateStore, SQLiteStateStore

    for obj in (SynthSpec, generate, range_prf, Explanation,
                CallbackSink, LogSink, MemoryStateStore, SQLiteStateStore):
        assert obj is not None
