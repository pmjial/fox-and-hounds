import os
import statistics
from datetime import datetime
from time import perf_counter
from uuid import uuid4

from board import Board, PlayerKind
from players import BasePlayer, LLMPlayer, MinimaxPlayer, RandomPlayer
from testbed_results import Configuration, Outcome, PlayerConfig, ResourceCost, RunResult, SideResourceCost

RUNS_FOLDER_PATH = "./runs"


def describe_player(player: BasePlayer, kind: PlayerKind) -> PlayerConfig:
    match player:
        case MinimaxPlayer():
            return PlayerConfig(
                kind=kind,
                player_type="minimax",
                name=None,
                depth=player.depth,
                heuristics=sorted(item.value for item in player.heuristics),
            )
        case LLMPlayer():
            return PlayerConfig.model_validate(
                {
                    "kind": kind,
                    "player_type": "llm",
                    "name": player.model_cfg.name,
                    "depth": None,
                    "heuristics": None,
                    "reasoning": player.reasoning.value,
                    "connection_id": player.connection_id,
                    "temperature": player.model_cfg.conn.temperature,
                }
            )
        case RandomPlayer():
            return PlayerConfig(kind=kind, player_type="random", name=None, depth=None, heuristics=None)
        case _:
            raise ValueError(f"Unsupported testbed player: {type(player).__name__}")


def collect_move(cost: SideResourceCost, player: BasePlayer, seconds: float) -> None:
    cost.moves += 1
    cost.decision_seconds += seconds
    if isinstance(player, MinimaxPlayer):
        cost.minimax_nodes += player.nodes
    elif isinstance(player, LLMPlayer):
        cost.llm_requests = (cost.llm_requests or 0) + player.usage.requests
        cost.llm_usage_complete = cost.llm_usage_complete and player.usage.complete
        if cost.llm_usage_complete:
            cost.llm_tokens_in = (cost.llm_tokens_in or 0) + player.usage.tokens_in
            cost.llm_tokens_out = (cost.llm_tokens_out or 0) + player.usage.tokens_out
        else:
            cost.llm_tokens_in = cost.llm_tokens_out = None


def run_games(
    timestamp: datetime,
    fox: BasePlayer,
    hounds: BasePlayer,
    *,
    board_sizes: list[int],
    n_runs: int = 10,
):
    if n_runs < 1:
        raise ValueError("n_runs must be positive")
    fox_config = describe_player(fox, PlayerKind.Fox)
    hounds_config = describe_player(hounds, PlayerKind.Hounds)
    os.makedirs(RUNS_FOLDER_PATH, exist_ok=True)
    run_id = str(uuid4())
    timestamp_str = timestamp.strftime("%Y%m%d%H%M%S")

    for board_size in board_sizes:
        turns: list[int] = []
        duration_times: list[float] = []
        fox_wins = 0
        costs = {PlayerKind.Fox: SideResourceCost(), PlayerKind.Hounds: SideResourceCost()}
        for kind, player in ((PlayerKind.Fox, fox), (PlayerKind.Hounds, hounds)):
            if isinstance(player, LLMPlayer):
                costs[kind].llm_requests = 0
                costs[kind].llm_tokens_in = costs[kind].llm_tokens_out = 0

        for _ in range(n_runs):
            start_s = perf_counter()
            board = Board(board_size)
            while not board.get_winner():
                turn = board.current_turn
                player = fox if turn == PlayerKind.Fox else hounds
                player_board = board.clone()
                decision_start = perf_counter()
                move = player.get_move(player_board)
                collect_move(costs[turn], player, perf_counter() - decision_start)
                if not board.make_move(move):
                    raise ValueError(f"{type(player).__name__} returned an illegal move")
            duration_times.append(perf_counter() - start_s)
            if board.get_winner() == PlayerKind.Fox:
                fox_wins += 1
            turns.append(board.turn_count)

        complete = all(cost.llm_usage_complete for cost in costs.values())
        games_result = RunResult(
            schema_version=2,
            run_id=run_id,
            configuration=Configuration(board_size=board_size, fox=fox_config, hounds=hounds_config, games=n_runs),
            outcome=Outcome(
                fox_wins=fox_wins,
                avg_turns=statistics.mean(turns),
                turn_std=statistics.stdev(turns) if len(turns) > 1 else 0.0,
            ),
            resource_cost=ResourceCost(
                llm_tokens_in=sum(cost.llm_tokens_in or 0 for cost in costs.values()) if complete else None,
                llm_tokens_out=sum(cost.llm_tokens_out or 0 for cost in costs.values()) if complete else None,
                llm_requests=sum(cost.llm_requests or 0 for cost in costs.values()),
                llm_usage_complete=complete,
                minimax_nodes=sum(cost.minimax_nodes for cost in costs.values()),
                total_seconds=sum(duration_times),
                fox=costs[PlayerKind.Fox],
                hounds=costs[PlayerKind.Hounds],
            ),
        )
        log_path = os.path.join(RUNS_FOLDER_PATH, f"{timestamp_str}.jsonl")
        with open(log_path, "a", encoding="utf-8") as fp:
            fp.write(games_result.model_dump_json() + "\n")


def main():
    timestamp = datetime.now()
    players = [
        RandomPlayer(),
        MinimaxPlayer(depth=1),
        MinimaxPlayer(depth=2),
        MinimaxPlayer(depth=4),
        MinimaxPlayer(depth=4),
    ]
    for fox in players:
        for hounds in players:
            run_games(timestamp, fox, hounds, board_sizes=[8], n_runs=20)


if __name__ == "__main__":
    main()
