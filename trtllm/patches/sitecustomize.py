"""Experiment-only patch: let DSpark confidence scheduling run on a Qwen3 target.

TensorRT-LLM refuses confidence scheduling unless the target model class declares
``supports_ragged_verification`` (only DeepSeek-V4 and Kimi K3 do). This file is
put on PYTHONPATH by run_smoke.sbatch when QWEN3_RAGGED=1, so Python imports it in
every process, including the executor workers and the profiler's subprocess. It
waits for ``modeling_qwen3`` to be imported and then sets the flag to True.

Whether the result is correct is what the experiment checks: greedy output with
scheduling on must match scheduling off.
"""
import importlib.abc
import importlib.util
import sys

_TARGET = "tensorrt_llm._torch.models.modeling_qwen3"


def _patch(module):
    cls = getattr(module, "Qwen3ForCausalLM", None)
    if cls is not None:
        cls.supports_ragged_verification = classmethod(lambda cls, model_config: True)
        print("[qwen3-ragged patch] Qwen3ForCausalLM.supports_ragged_verification -> True",
              file=sys.stderr, flush=True)


class _Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self._inner = inner

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        _patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader)
        return spec


sys.meta_path.insert(0, _Finder())
