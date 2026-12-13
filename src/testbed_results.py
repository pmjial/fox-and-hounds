"""Versioned aggregate testbed results (no analysis dependencies)."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from board import PlayerKind
from players import LLMPlayerContext, LLMPlayerReasoning

Count = Annotated[int, Field(strict=True, ge=0)]
Measurement = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]


class ResultModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PlayerConfig(ResultModel):
    kind: PlayerKind
    name: str | None
    depth: Annotated[int, Field(strict=True, ge=1)] | None
    heuristics: list[str] | None
    player_type: Literal["random", "minimax", "llm"] | None = None
    reasoning: LLMPlayerReasoning | None = None
    context: LLMPlayerContext | None = None
    connection_id: str | None = None
    temperature: Annotated[float, Field(allow_inf_nan=False)] | None = None


class Configuration(ResultModel):
    board_size: Annotated[int, Field(strict=True, ge=4, multiple_of=2)]
    fox: PlayerConfig
    hounds: PlayerConfig
    games: Annotated[int, Field(strict=True, ge=1)]


class Outcome(ResultModel):
    fox_wins: Count
    avg_turns: Measurement
    turn_std: Measurement


class SideResourceCost(ResultModel):
    moves: Count = 0
    decision_seconds: Measurement = 0.0
    minimax_nodes: Count = 0
    llm_requests: Count | None = None
    llm_tokens_in: Count | None = None
    llm_tokens_out: Count | None = None
    llm_usage_complete: bool = True


class ResourceCost(ResultModel):
    llm_tokens_in: Count | None
    llm_tokens_out: Count | None
    llm_requests: Count | None
    minimax_nodes: Count
    total_seconds: Measurement
    llm_usage_complete: bool | None = None
    fox: SideResourceCost | None = None
    hounds: SideResourceCost | None = None


class RunResult(ResultModel):
    schema_version: Literal[1, 2] = 1
    run_id: Annotated[str, Field(min_length=1)]
    configuration: Configuration
    outcome: Outcome
    resource_cost: ResourceCost | None

    @model_validator(mode="after")
    def validate_summary(self) -> Self:
        cfg = self.configuration
        if cfg.fox.kind != PlayerKind.Fox or cfg.hounds.kind != PlayerKind.Hounds:
            raise ValueError("Player kinds must match their fox/hounds roles")
        if self.outcome.fox_wins > cfg.games:
            raise ValueError("Fox wins cannot exceed games")
        if cfg.games == 1 and self.outcome.turn_std != 0:
            raise ValueError("A singleton batch must have zero turn standard deviation")
        if self.schema_version == 2:
            for player in (cfg.fox, cfg.hounds):
                if player.player_type is None:
                    raise ValueError("Version 2 requires explicit player_type")
                if player.player_type == "minimax" and (player.depth is None or player.heuristics is None):
                    raise ValueError("Minimax requires depth and heuristics")
                if player.player_type == "llm" and (not player.name or player.reasoning is None):
                    raise ValueError("LLM requires model name and reasoning")
            cost = self.resource_cost
            if cost is None or cost.fox is None or cost.hounds is None:
                raise ValueError("Version 2 requires per-side resources")
            for player, side in ((cfg.fox, cost.fox), (cfg.hounds, cost.hounds)):
                if player.player_type == "llm":
                    if side.llm_requests is None:
                        raise ValueError("LLM request count must be recorded")
                    tokens = (side.llm_tokens_in, side.llm_tokens_out)
                    if side.llm_usage_complete and any(value is None for value in tokens):
                        raise ValueError("LLM token availability must match completeness")
                    if not side.llm_usage_complete and any(value is not None for value in tokens):
                        raise ValueError("LLM token availability must match completeness")
                elif any(value is not None for value in (side.llm_requests, side.llm_tokens_in, side.llm_tokens_out)):
                    raise ValueError("Non-LLM token/request metrics must be null (not applicable)")
            if cost.minimax_nodes != cost.fox.minimax_nodes + cost.hounds.minimax_nodes:
                raise ValueError("Combined node count must equal side totals")
            requests = sum(side.llm_requests or 0 for side in (cost.fox, cost.hounds))
            complete = all(side.llm_usage_complete for side in (cost.fox, cost.hounds))
            if cost.llm_requests != requests or cost.llm_usage_complete != complete:
                raise ValueError("Combined LLM request count/completeness must match side totals")
            for metric in ("llm_tokens_in", "llm_tokens_out"):
                expected = sum(getattr(side, metric) or 0 for side in (cost.fox, cost.hounds)) if complete else None
                if getattr(cost, metric) != expected:
                    raise ValueError("Combined LLM token count must match side availability/totals")
        return self
