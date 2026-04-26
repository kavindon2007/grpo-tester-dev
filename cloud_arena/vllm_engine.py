from __future__ import annotations

import asyncio
from typing import List, Optional

try:
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
except Exception as exc:  # pragma: no cover - optional dependency
    AsyncEngineArgs = None  # type: ignore[assignment]
    AsyncLLMEngine = None  # type: ignore[assignment]
    SamplingParams = None  # type: ignore[assignment]
    _VLLM_IMPORT_ERROR: Optional[Exception] = exc
else:
    _VLLM_IMPORT_ERROR = None


class VLLMEngine:
    """High-throughput batched generation wrapper for optional vLLM backends."""

    def __init__(
        self,
        model_id: str,
        *,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.8,
        max_tokens: int = 128,
        top_p: float = 0.95,
    ) -> None:
        if AsyncEngineArgs is None or AsyncLLMEngine is None or SamplingParams is None:
            raise RuntimeError("vLLM is not installed in this environment.") from _VLLM_IMPORT_ERROR

        engine_args = AsyncEngineArgs(
            model=model_id,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        self.engine = AsyncLLMEngine.from_engine_args(engine_args)
        self.max_tokens = max_tokens
        self.top_p = top_p

    async def _generate_one(self, prompt: str, request_id: str, sampling_params) -> str:
        final_output = None
        async for request_output in self.engine.generate(prompt, sampling_params, request_id):
            final_output = request_output
        if final_output is None or not getattr(final_output, "outputs", None):
            return ""
        return str(final_output.outputs[0].text)

    async def batch_generate(self, prompts: List[str], temperature: float = 0.8) -> List[str]:
        if SamplingParams is None:
            raise RuntimeError("vLLM sampling params are unavailable.") from _VLLM_IMPORT_ERROR

        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
        )
        tasks = [
            self._generate_one(prompt, f"request-{idx}", sampling_params)
            for idx, prompt in enumerate(prompts)
        ]
        return list(await asyncio.gather(*tasks))

    def shutdown(self) -> None:
        if hasattr(self.engine, "shutdown_background_loop"):
            self.engine.shutdown_background_loop()
