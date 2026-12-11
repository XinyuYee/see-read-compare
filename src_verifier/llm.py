"""Thin wrapper around an OpenAI-compatible chat API used by every SRC stage."""
import os


class LLMJudge:
    GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

    # USD per 1M tokens, used only for the cost estimate printed after a run.
    PRICING = {
        "gemini-2.5-flash": {"in": 0.30, "out": 2.50},
        "gemini-2.5-pro": {"in": 1.25, "out": 10.00},
        "gpt-5.1": {"in": 1.25, "out": 10.00},
    }

    def __init__(self, model: str = "gemini-2.5-flash", api_key: str = None,
                 base_url: str = None, reasoning_effort: str = "medium"):
        from openai import OpenAI
        if base_url is None:
            if model.startswith("gemini"):
                base_url = self.GEMINI_BASE_URL
            else:
                base_url = os.environ.get("OPENAI_BASE_URL")
        if api_key is None:
            if model.startswith("gemini"):
                api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            else:
                api_key = os.environ.get("OPENAI_API_KEY")
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def _is_reasoning_model(self) -> bool:
        return self.model.startswith(("gpt-5", "o1", "o3"))

    def _record_usage(self, response):
        usage = response.usage
        if usage:
            self.total_input_tokens += usage.prompt_tokens
            self.total_output_tokens += usage.completion_tokens

    def call(self, system_prompt: str, user_prompt: str, temperature: float = 0.0,
             max_tokens: int = None) -> str:
        kwargs = dict(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        if self._is_reasoning_model():
            kwargs["max_completion_tokens"] = max_tokens or 4096
            kwargs["reasoning_effort"] = self.reasoning_effort
        else:
            if max_tokens:
                kwargs["max_tokens"] = max_tokens
            kwargs["temperature"] = temperature
        response = self.client.chat.completions.create(**kwargs)
        self._record_usage(response)
        return response.choices[0].message.content

    def call_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        kwargs = dict(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
        )
        if not self._is_reasoning_model():
            kwargs["temperature"] = temperature
        response = self.client.chat.completions.create(**kwargs)
        self._record_usage(response)
        return response.choices[0].message.content

    def get_cost_estimate(self) -> dict:
        price = self.PRICING.get(self.model)
        cost = None
        if price:
            cost = round(self.total_input_tokens * price["in"] / 1e6
                         + self.total_output_tokens * price["out"] / 1e6, 4)
        return {
            "model": self.model,
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "estimated_cost_usd": cost,
        }
