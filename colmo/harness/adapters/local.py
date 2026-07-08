from __future__ import annotations

from colmo.harness.adapters.cloud import CloudAdapter


class LocalAdapter(CloudAdapter):
    """Local model on DGX Spark via OpenAI-compatible endpoint (vLLM/Ollama)."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key_env: str = "LOCAL_API_KEY",
        cache=None,
        dry_run: bool = False,
        max_tokens: int | None = None,
        timeout_seconds: float = 120.0,
    ):
        super().__init__(
            model=model,
            api_key_env=api_key_env,
            base_url=base_url,
            input_cost_per_1m=0.0,
            output_cost_per_1m=0.0,
            cache=cache,
            dry_run=dry_run,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
        )
        self.role = "local"

    def _mock_response(self, messages):
        resp = super()._mock_response(messages)
        resp.content = resp.content.replace("dry-run", "local-dry-run")
        return resp
