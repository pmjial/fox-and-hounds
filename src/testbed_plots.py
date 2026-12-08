"""Presentation helpers for standard testbed experiments."""

import json
import warnings
from collections import Counter
from collections.abc import Mapping, Sequence
from math import isfinite
from textwrap import fill
from typing import Literal

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import EngFormatter, PercentFormatter
from pandas.io.formats.style import Styler

from players import Heuristic

Palette = Mapping[str, tuple[float, float, float]]


def _column(frame: pd.DataFrame, name: str) -> pd.Series:
    column = frame[name]
    if not isinstance(column, pd.Series):
        raise ValueError(f"Expected a unique column named {name!r}")
    return column


def standard_batches(batches: pd.DataFrame) -> pd.DataFrame:
    """Keep the notebook's fixed experiment assumptions out of the loader."""
    full_set = frozenset(item.value for item in Heuristic)
    selected = _column(batches, "board_size").eq(8)
    for side in ("fox", "hounds"):
        selected &= _column(batches, f"{side}_type").ne("minimax") | _column(batches, f"{side}_heuristics").map(
            lambda values: frozenset(values) == full_set
        )
    result = pd.DataFrame(batches.loc[selected]).copy()
    if result.empty:
        raise ValueError("No standard experiments remain. Select results from the default testbed configuration.")
    excluded = len(batches) - len(result)
    if excluded:
        warnings.warn(f"Excluded {excluded} nonstandard experiment batches.", stacklevel=2)
    return result


def player_labels(batches: pd.DataFrame) -> dict[str, str]:
    """Create short names without changing the configuration keys."""
    labels: dict[str, str] = {}
    for record in batches.to_dict(orient="records"):
        for side in ("fox", "hounds"):
            key = str(record[f"{side}_key"])
            kind = record[f"{side}_type"]
            if kind == "minimax":
                label = f"Minimax (depth {int(record[f'{side}_depth'])})"
            elif kind == "llm":
                reasoning = {"direct": "Direct", "cot": "CoT"}.get(record[f"{side}_reasoning"], "unknown reasoning")
                label = f"{record[f'{side}_model']} ({reasoning})"
            else:
                label = "Random" if kind == "random" else "Unknown player"
            labels[key] = label
    counts = Counter(labels.values())
    for key, label in labels.items():
        if counts[label] > 1:
            settings = json.loads(key)
            if settings["type"] == "llm":
                connection = settings["connection_id"] or "unknown connection"
                temperature = settings["temperature"]
                labels[key] = f"{label}\n{connection}, T={temperature if temperature is not None else 'default'}"
    if len(set(labels.values())) != len(labels):
        raise ValueError(
            "Some players cannot be distinguished by their recorded settings. Select narrower input files."
        )
    return labels


def player_order(labels: Mapping[str, str]) -> list[str]:
    def sort_key(key: str) -> tuple[int, int, str]:
        settings = json.loads(key)
        rank = {"random": 0, "minimax": 1, "llm": 2}.get(settings["type"], 3)
        return rank, settings["depth"] or 0, labels[key]

    return [labels[key] for key in sorted(labels, key=sort_key)]


def player_palette(order: Sequence[str]) -> dict[str, tuple[float, float, float]]:
    return {
        label: (color[0], color[1], color[2])
        for label, color in zip(order, sns.color_palette("colorblind", n_colors=len(order)), strict=True)
    }


def display_matchups(matchups: pd.DataFrame, labels: Mapping[str, str]) -> pd.DataFrame:
    result = matchups.copy()
    for side in ("fox", "hounds"):
        result[side] = _column(result, f"{side}_key").map(labels)
        if _column(result, side).isna().any():
            raise ValueError("A matchup is missing a player display name")
    _unique_matchups(result)
    return result


def _unique_matchups(matchups: pd.DataFrame) -> None:
    if matchups.duplicated(["fox", "hounds"]).any():
        raise ValueError(
            "Some separate result groups have identical visible matchups. "
            "Select compatible input files; incompatible groups cannot be combined."
        )


def format_table(frame: pd.DataFrame, headings: Mapping[str, str], formats: Mapping[str, str] | None = None) -> Styler:
    visible = pd.DataFrame(frame[list(headings)]).rename(columns=dict(headings))
    style = visible.style
    style.format(formats or {}, na_rep="Unavailable")
    style.hide(axis="index")
    style.set_properties(**{"text-align": "left", "padding": "6px 12px"})
    style.set_table_styles([{"selector": "th", "props": [("text-align", "left"), ("padding", "8px 12px")]}])
    return style


def configure_plots() -> None:
    sns.set_theme(
        style="whitegrid",
        palette="colorblind",
        rc={
            "font.size": 11,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.alpha": 0.25,
            "figure.dpi": 110,
            "savefig.dpi": 180,
        },
    )


def _wrapped(labels: Sequence[str]) -> list[str]:
    return [fill(label, width=28) for label in labels]


def _height(labels: Sequence[str]) -> float:
    return max(3.6, 1.8 + sum(0.35 + 0.24 * (label.count("\n") + 1) for label in _wrapped(labels)))


def _ordered(frame: pd.DataFrame, column: str, order: Sequence[str]) -> pd.DataFrame:
    positions = {label: index for index, label in enumerate(order)}
    if not _column(frame, column).isin(positions).all():
        raise ValueError("Plot ordering is missing a player")
    return pd.DataFrame(frame.iloc[_column(frame, column).map(positions).argsort()]).copy()


def plot_win_rates(matchups: pd.DataFrame, order: Sequence[str]) -> Figure:
    _unique_matchups(matchups)
    rates = matchups.pivot(index="fox", columns="hounds", values="fox_win_rate")
    rows = [label for label in order if label in rates.index]
    columns = [label for label in order if label in rates.columns]
    rates = rates.reindex(index=rows, columns=columns)
    fig, ax = plt.subplots(figsize=(max(7.5, len(columns) * 1.7 + 2.5), _height(rows) + 1.5), layout="constrained")
    ax.set_facecolor("#eeeeee")
    sns.heatmap(
        rates,
        annot=True,
        fmt=".0%",
        annot_kws={"fontsize": 12},
        vmin=0,
        vmax=1,
        cmap="Blues",
        linewidths=1,
        linecolor="white",
        mask=rates.isna(),
        cbar_kws={"label": "Fox victories", "format": PercentFormatter(1)},
        ax=ax,
    )
    ax.set_xticklabels(_wrapped(columns), rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticklabels(_wrapped(rows), rotation=0)
    ax.set(title="Fox win rate", xlabel="Hounds player", ylabel="Fox player")
    return fig


def _seconds(value: float) -> str:
    if value == 0:
        return "0 s"
    if value >= 1:
        return f"{value:.2f} s"
    if value >= 0.001:
        return f"{value * 1_000:.1f} ms"
    return f"{value * 1_000_000:.1f} us"


def _tokens(value: float) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}k"
    return f"{value:,.0f}"


def _bars(
    ax: Axes,
    players: Sequence[str],
    values: Sequence[float | None],
    palette: Palette,
    *,
    percentage: bool = False,
) -> None:
    known = [value for value in values if value is not None and isfinite(value)]
    limit = 1.2 if percentage else (max(known, default=0) or 1) * 1.35
    for index, (player, value) in enumerate(zip(players, values, strict=True)):
        if value is None or not isfinite(value):
            ax.annotate(
                "Unavailable", (0, index), xytext=(5, 0), textcoords="offset points", va="center", color="#666666"
            )
        else:
            bar = ax.barh(index, value, height=0.6, color=palette[player])
            ax.bar_label(bar, labels=[f"{value:.0%}" if percentage else _seconds(value)], padding=6, fontsize=10)
    ax.set_yticks(range(len(players)), labels=_wrapped(players))
    ax.set_ylim(len(players) - 0.5, -0.5)
    ax.set_xlim(0, limit)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    if percentage:
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1))
    else:
        ax.xaxis.set_major_formatter(EngFormatter(unit="s"))
    sns.despine(ax=ax, left=True)


def plot_matchup_comparison(
    matchups: pd.DataFrame, role: Literal["fox", "hounds"], order: Sequence[str], palette: Palette
) -> Figure:
    _unique_matchups(matchups)
    opponent = "hounds" if role == "fox" else "fox"
    if _column(matchups, opponent).nunique() != 1:
        raise ValueError("A comparison must hold the opponent fixed")
    group = _ordered(matchups, role, order)
    players = _column(group, role).tolist()
    fig, axes = plt.subplots(1, 2, figsize=(13, _height(players)), sharey=True, layout="constrained")
    _bars(axes[0], players, _column(group, f"{role}_win_rate").tolist(), palette, percentage=True)
    _bars(axes[1], players, _column(group, "seconds_per_game").tolist(), palette)
    axes[0].set(title="Win rate", xlabel=f"{role.title()} victories")
    axes[1].set(title="Whole-game runtime", xlabel="Time per game (both players + loop)")
    axes[1].tick_params(axis="y", left=False)
    opponent_label = str(_column(group, opponent).iloc[0])
    fig.suptitle(f"{role.title()} player comparison\nOpponent: {fill(opponent_label, width=70)}", fontsize=14)
    return fig


def plot_decision_time(group: pd.DataFrame, order: Sequence[str], palette: Palette) -> Figure | None:
    if not _column(group, "decision_seconds_per_move").notna().any():
        return None
    group = _ordered(group, "player", order)
    players = _column(group, "player").tolist()
    fig, ax = plt.subplots(figsize=(9, _height(players)), layout="constrained")
    _bars(ax, players, _column(group, "decision_seconds_per_move").tolist(), palette)
    role = str(_column(group, "side").iloc[0]).title()
    opponent = str(_column(group, "opponent").iloc[0])
    ax.set(title=f"{role} decision time\nOpponent: {fill(opponent, width=60)}", xlabel="Time per move")
    return fig


def plot_llm_tokens(group: pd.DataFrame, order: Sequence[str]) -> Figure | None:
    metrics = ["llm_tokens_in_per_game", "llm_tokens_out_per_game"]
    if not any(_column(group, metric).notna().any() for metric in metrics):
        return None
    group = _ordered(group, "player", order)
    players = _column(group, "player").tolist()
    fig, ax = plt.subplots(figsize=(10, _height(players) + 0.5), layout="constrained")
    colors = sns.color_palette("colorblind", n_colors=2)
    legend_handles: list[Patch] = []
    maximum = 0.0
    for metric, offset, title, color in zip(
        metrics, (-0.18, 0.18), ("Input tokens", "Output tokens"), colors, strict=True
    ):
        for index, value in enumerate(_column(group, metric)):
            position = index + offset
            if value is None or not isfinite(value):
                ax.annotate(
                    "Unavailable",
                    (0, position),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    color="#666666",
                )
                continue
            maximum = max(maximum, value)
            bar = ax.barh(position, value, height=0.32, color=color)
            ax.bar_label(bar, labels=[_tokens(value)], padding=5, fontsize=10)
        legend_handles.append(Patch(facecolor=color, label=title))
    ax.set_yticks(range(len(players)), labels=_wrapped(players))
    ax.set_ylim(len(players) - 0.5, -0.5)
    ax.set_xlim(0, (maximum or 1) * 1.35)
    ax.xaxis.set_major_formatter(EngFormatter())
    role = str(_column(group, "side").iloc[0]).title()
    opponent = str(_column(group, "opponent").iloc[0])
    ax.set(title=f"{role} LLM token usage\nOpponent: {fill(opponent, width=60)}", xlabel="Tokens per game")
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    sns.despine(ax=ax, left=True)
    return fig
