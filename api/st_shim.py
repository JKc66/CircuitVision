"""A stand-in for the `streamlit` module so src/ can run unchanged under FastAPI.

The pipeline functions in src/ write their messages, JSON blocks and plots through
`st.*` calls and keep some state in `st.session_state`. This shim captures all of
that per thread, so each request or job can read back what the pipeline "displayed".
"""
import io
import sys
import threading
import types
from contextlib import contextmanager


class _State(dict):
    """dict with attribute access, like st.session_state."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        self.pop(name, None)


class _Ctx(threading.local):
    def __init__(self):
        self.reset()

    def reset(self):
        self.session_state = _State()
        self.messages = []   # [{"level": "warning", "text": "..."}]
        self.blocks = []     # [{"type": "json"|"code"|"markdown"|"plot", ...}]


_ctx = _Ctx()


class _Null:
    """Context manager / container stand-in that swallows any call."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __getattr__(self, name):
        return getattr(_module, name)

    def __call__(self, *a, **k):
        return self


class _ShimModule(types.ModuleType):
    @property
    def session_state(self):
        return _ctx.session_state

    # --- messages -------------------------------------------------------
    def _msg(self, level, body):
        _ctx.messages.append({"level": level, "text": str(body)})

    def warning(self, body, *a, **k):
        self._msg("warning", body)

    def error(self, body, *a, **k):
        self._msg("error", body)

    def info(self, body, *a, **k):
        self._msg("info", body)

    def success(self, body, *a, **k):
        self._msg("success", body)

    def toast(self, body, *a, **k):
        self._msg("info", body)

    # --- content blocks -------------------------------------------------
    def json(self, obj, *a, **k):
        _ctx.blocks.append({"type": "json", "data": obj})

    def code(self, body, language=None, *a, **k):
        _ctx.blocks.append({"type": "code", "text": str(body), "language": language})

    def markdown(self, body, *a, **k):
        if not k.get("unsafe_allow_html"):
            _ctx.blocks.append({"type": "markdown", "text": str(body)})

    def caption(self, body, *a, **k):
        _ctx.blocks.append({"type": "caption", "text": str(body)})

    def pyplot(self, fig=None, *a, **k):
        if fig is None:
            return
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, bbox_inches="tight",
                    facecolor="#121212", edgecolor="none")
        _ctx.blocks.append({"type": "plot", "png": buf.getvalue()})

    # --- layout ---------------------------------------------------------
    def columns(self, spec, *a, **k):
        n = spec if isinstance(spec, int) else len(spec)
        return [_Null() for _ in range(n)]

    def tabs(self, labels, *a, **k):
        return [_Null() for _ in labels]

    def expander(self, *a, **k):
        return _Null()

    def container(self, *a, **k):
        return _Null()

    def empty(self, *a, **k):
        return _Null()

    def spinner(self, *a, **k):
        return _Null()

    # --- control flow ---------------------------------------------------
    def rerun(self, *a, **k):
        pass

    def stop(self, *a, **k):
        raise RuntimeError("st.stop() called by pipeline")

    def cache_resource(self, *a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

    cache_data = cache_resource

    def __getattr__(self, name):
        # Module dunders (__file__, __path__, ...) must stay missing: inspect and
        # torch walk sys.modules and break if they get a function back.
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        # Anything else (st.image, st.button, ...) becomes a harmless no-op.
        return lambda *a, **k: _Null()


_module = _ShimModule("streamlit")


def install():
    """Make `import streamlit` return the shim. Call before importing src."""
    sys.modules["streamlit"] = _module
    return _module


@contextmanager
def capture(session_state=None):
    """Run pipeline code with a fresh per-thread st context; yields the context."""
    _ctx.reset()
    if session_state is not None:
        _ctx.session_state.update(session_state)
    try:
        yield _ctx
    finally:
        pass
