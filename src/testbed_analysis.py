"""Loading and mathematically pooled summaries of aggregate JSONL results."""

import glob
import json
from collections.abc import Iterable
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from testbed_results import PlayerConfig, RunResult


@dataclass(frozen=True)
class LoadedResult:
    result: RunResult
    source: Path
    line: int


def load_results(paths: str | Path | Iterable[str | Path]) -> list[LoadedResult]:
    """Load selected files once; preserve all records and their provenance."""
    selections = [paths] if isinstance(paths, (str, Path)) else list(paths)
    files: set[Path] = set()
    for selection in selections:
        matches = [Path(match).resolve() for match in glob.glob(str(selection))]
        if not matches:
            raise ValueError(f"No result files matched {selection!s}")
        files.update(matches)
    if not files:
        raise ValueError("No result files selected")
    loaded: list[LoadedResult] = []
    for path in sorted(files):
        if not path.is_file():
            raise ValueError(f"Result input is not a file: {path}")
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    result = RunResult.model_validate_json(line)
                except ValidationError as error:
                    raise ValueError(f"{path}:{line_number}: invalid testbed result: {error}") from error
                loaded.append(LoadedResult(result, path, line_number))
    if not loaded:
        raise ValueError("Selected result files contain no records")
    return loaded


def player_identity(player: PlayerConfig, result: RunResult) -> dict[str, object]:
    """Normalize legacy heuristics and avoid pooling unidentified LLM settings."""
    algorithm = player.player_type or ("minimax" if player.depth is not None else "llm" if player.name else "unknown")
    heuristics = tuple(sorted(value.rsplit(".", 1)[-1].lower() for value in (player.heuristics or [])))
    complete = result.schema_version == 2 and (algorithm != "llm" or player.connection_id is not None)
    settings = {
        "type": algorithm,
        "model": player.name,
        "depth": player.depth,
        "heuristics": heuristics,
        "reasoning": player.reasoning,
        "context": player.context,
        "connection_id": player.connection_id,
        "temperature": player.temperature,
    }
    if algorithm == "minimax":
        label = f"minimax d{player.depth} [{', '.join(heuristics)}]"
    elif algorithm == "llm":
        label = (
            f"{player.name} / {player.reasoning or 'unknown reasoning'}"
            f" / {player.connection_id or 'unknown connection'} / T={player.temperature}"
        )
        if player.context is not None:
            label += f" / {player.context}"
    else:
        label = algorithm
    if result.schema_version == 1:
        label += " [legacy]"
    if algorithm == "llm" and not complete:
        settings["unidentified_run"] = result.run_id
        label += f" [run {result.run_id}]"
    return {
        "key": json.dumps(settings, sort_keys=True),
        "label": label,
        "type": algorithm,
        "model": player.name,
        "reasoning": player.reasoning,
        "depth": player.depth,
        "heuristics": heuristics,
        "metadata_complete": complete,
    }


def batch_table(loaded: Iterable[LoadedResult]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for item in loaded:
        result = item.result
        cfg, outcome, cost = result.configuration, result.outcome, result.resource_cost
        row: dict[str, object] = {
            "source": str(item.source),
            "line": item.line,
            "run_id": result.run_id,
            "schema_version": result.schema_version,
            "board_size": cfg.board_size,
            "games": cfg.games,
            "fox_wins": outcome.fox_wins,
            "avg_turns": outcome.avg_turns,
            "turn_std": outcome.turn_std,
            "total_seconds": cost.total_seconds if cost else None,
            "minimax_nodes": cost.minimax_nodes if cost else None,
        }
        for side in ("fox", "hounds"):
            identity = player_identity(getattr(cfg, side), result)
            row.update({f"{side}_{key}": value for key, value in identity.items()})
            resources = getattr(cost, side) if cost and result.schema_version == 2 else None
            for metric in (
                "moves",
                "decision_seconds",
                "minimax_nodes",
                "llm_requests",
                "llm_tokens_in",
                "llm_tokens_out",
            ):
                row[f"{side}_{metric}"] = getattr(resources, metric) if resources else None
            is_llm = identity["type"] == "llm"
            row[f"{side}_llm_applicable"] = is_llm
            row[f"{side}_llm_usage_complete"] = resources.llm_usage_complete if resources and is_llm else False
        llm_present = row["fox_llm_applicable"] or row["hounds_llm_applicable"]
        row["llm_applicable"] = llm_present
        row["llm_usage_complete"] = bool(
            llm_present and cost and result.schema_version == 2 and cost.llm_usage_complete
        )
        for metric in ("llm_requests", "llm_tokens_in", "llm_tokens_out"):
            row[metric] = getattr(cost, metric) if cost and result.schema_version == 2 and llm_present else None
        rows.append(row)
    return pd.DataFrame(rows)


def side_table(batches: pd.DataFrame) -> pd.DataFrame:
    """One row per side, without copying combined resource totals."""
    frames: list[pd.DataFrame] = []
    for side, opponent in (("fox", "hounds"), ("hounds", "fox")):
        frame = pd.DataFrame(batches[["source", "line", "run_id", "schema_version", "board_size", "games"]]).copy()
        frame["side"] = side
        frame["wins"] = batches["fox_wins"] if side == "fox" else batches["games"] - batches["fox_wins"]
        for field in ("key", "label", "type", "model", "reasoning", "depth", "heuristics", "metadata_complete"):
            frame[field] = batches[f"{side}_{field}"]
        frame["opponent_key"] = batches[f"{opponent}_key"]
        frame["opponent"] = batches[f"{opponent}_label"]
        for metric in (
            "moves",
            "decision_seconds",
            "minimax_nodes",
            "llm_requests",
            "llm_tokens_in",
            "llm_tokens_out",
            "llm_applicable",
            "llm_usage_complete",
        ):
            frame[metric] = batches[f"{side}_{metric}"]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _column(frame: pd.DataFrame, name: str) -> pd.Series:
    values = frame[name]
    if not isinstance(values, pd.Series):
        raise ValueError(f"Expected a unique column named {name!r}")
    return values


def _known_total(group: pd.DataFrame, column: str) -> float | None:
    values = _column(group, column)
    return values.sum() if values.notna().all() else None


def _resource_summary(group: pd.DataFrame, games: int) -> dict[str, object]:
    row: dict[str, object] = {}
    for metric in ("minimax_nodes", "llm_requests", "llm_tokens_in", "llm_tokens_out"):
        total = _known_total(group, metric)
        row[metric] = total
        row[f"{metric}_per_game"] = total / games if total is not None else None
    applicable = _column(group, "llm_applicable")
    games_column = _column(group, "games")
    row["llm_games"] = int(games_column[applicable].sum())
    row["llm_measured_games"] = int(games_column[applicable & _column(group, "llm_usage_complete")].sum())
    return row


MATCHUP_KEYS = ["schema_version", "board_size", "fox_key", "hounds_key"]


def aggregate_matchups(batches: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for _, group in batches.groupby(MATCHUP_KEYS, sort=True, dropna=False):
        counts = _column(group, "games")
        means = _column(group, "avg_turns")
        games = int(counts.sum())
        mean = float((counts * means).sum() / games)
        squared = ((counts - 1) * _column(group, "turn_std") ** 2 + counts * (means - mean) ** 2).sum()
        seconds = _known_total(group, "total_seconds")
        wins = int(_column(group, "fox_wins").sum())
        row: dict[str, object] = {key: _column(group, key).iloc[0] for key in MATCHUP_KEYS}
        row.update(
            fox=_column(group, "fox_label").iloc[0],
            hounds=_column(group, "hounds_label").iloc[0],
            batches=len(group),
            games=games,
            fox_wins=wins,
            hounds_wins=games - wins,
            fox_win_rate=wins / games,
            hounds_win_rate=1 - wins / games,
            avg_turns=mean,
            turn_std=sqrt(float(squared) / (games - 1)) if games > 1 else 0.0,
            total_seconds=seconds,
            seconds_per_game=seconds / games if seconds is not None else None,
        )
        row.update(_resource_summary(group, games))
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_sides(sides: pd.DataFrame) -> pd.DataFrame:
    keys = ["schema_version", "board_size", "side", "key", "opponent_key"]
    rows: list[dict[str, object]] = []
    for _, group in sides.groupby(keys, sort=True, dropna=False):
        games = int(_column(group, "games").sum())
        moves = _known_total(group, "moves")
        seconds = _known_total(group, "decision_seconds")
        row: dict[str, object] = {key: _column(group, key).iloc[0] for key in keys}
        row.update(
            player=_column(group, "label").iloc[0],
            opponent=_column(group, "opponent").iloc[0],
            player_type=_column(group, "type").iloc[0],
            depth=_column(group, "depth").iloc[0],
            games=games,
            win_rate=int(_column(group, "wins").sum()) / games,
            moves=moves,
            decision_seconds=seconds,
            decision_seconds_per_move=seconds / moves if seconds is not None and moves else None,
        )
        row.update(_resource_summary(group, games))
        rows.append(row)
    return pd.DataFrame(rows)
