"""OpenAI-compatible judge for triage diagnosis quality."""

from openai import OpenAI
from pydantic import SecretStr

from ci_triage_agent.evaluation import GoldenQuery
from ci_triage_agent.fixtures import TriageFixture
from ci_triage_agent.model_evaluation import JudgeScore
from ci_triage_agent.models import TriageResult
from ci_triage_agent.tracing import ModelUsage


class OpenAICompatibleJudge:
    """Score one diagnosis without sharing prompts through application tracing."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: SecretStr | None,
        timeout_seconds: float,
        max_output_tokens: int,
    ) -> None:
        self.model = model
        self._max_output_tokens = max_output_tokens
        self.last_usage: ModelUsage | None = None
        self._client = OpenAI(
            base_url=base_url,
            api_key=api_key.get_secret_value() if api_key else "not-required",
            timeout=timeout_seconds,
        )

    def score(
        self,
        query: GoldenQuery,
        fixture: TriageFixture,
        result: TriageResult,
    ) -> JudgeScore:
        """Compare a structured diagnosis with frozen public evidence."""
        prompt = (
            "Score the diagnosis from 0 to 1 for cause quality and grounding. "
            "The expected category is authoritative. Penalize invented repository facts and "
            "evidence not traceable to the supplied run. Return JSON only.\n\n"
            f"Expected category: {query.expected_category.value}\n"
            f"Query: {query.query}\n"
            f"Fixture: {fixture.model_dump(mode='json')}\n"
            f"Diagnosis: {result.model_dump(mode='json')}\n"
            f"Schema: {JudgeScore.model_json_schema()}"
        )
        self.last_usage = None
        completion = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "Evaluate objectively at temperature zero. Return JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
            max_completion_tokens=self._max_output_tokens,
            temperature=0,
        )
        usage = getattr(completion, "usage", None)
        if usage is not None:
            self.last_usage = ModelUsage(
                model=self.model,
                input_tokens=usage.prompt_tokens,
                output_tokens=usage.completion_tokens,
            )
        content = completion.choices[0].message.content
        if not content:
            raise ValueError("judge returned an empty structured response")
        return JudgeScore.model_validate_json(content)
