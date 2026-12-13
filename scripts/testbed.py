import os
import statistics
from datetime import datetime
from time import perf_counter
from uuid import uuid4

from board import Board, PlayerKind
from players import BasePlayer, LLMPlayer, LLMPlayerContext, LLMPlayerReasoning, MinimaxPlayer, RandomPlayer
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
                    "context": player.context.value,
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


def fold_side_cost(total: SideResourceCost, game_cost: SideResourceCost) -> None:
    total.moves += game_cost.moves
    total.decision_seconds += game_cost.decision_seconds
    total.minimax_nodes += game_cost.minimax_nodes
    if game_cost.llm_requests is not None:
        total.llm_requests = (total.llm_requests or 0) + game_cost.llm_requests
    if game_cost.llm_usage_complete:
        if total.llm_usage_complete:
            if game_cost.llm_tokens_in is not None:
                total.llm_tokens_in = (total.llm_tokens_in or 0) + game_cost.llm_tokens_in
            if game_cost.llm_tokens_out is not None:
                total.llm_tokens_out = (total.llm_tokens_out or 0) + game_cost.llm_tokens_out
        else:
            total.llm_usage_complete = False
            total.llm_tokens_in = None
            total.llm_tokens_out = None
    else:
        total.llm_usage_complete = False
        total.llm_tokens_in = None
        total.llm_tokens_out = None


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
    log_path = os.path.join(RUNS_FOLDER_PATH, f"{timestamp_str}.jsonl")

    for board_size in board_sizes:
        games = []
        for _ in range(n_runs):
            start_s = perf_counter()
            board = Board(board_size)
            costs = {PlayerKind.Fox: SideResourceCost(), PlayerKind.Hounds: SideResourceCost()}
            while not board.get_winner():
                turn = board.current_turn
                player = fox if turn == PlayerKind.Fox else hounds
                player_board = board.clone()
                decision_start = perf_counter()
                move = player.get_move(player_board)
                collect_move(costs[turn], player, perf_counter() - decision_start)
                if not board.make_move(move):
                    raise ValueError(f"{type(player).__name__} returned an illegal move")
            duration = perf_counter() - start_s
            games.append(
                {
                    "fox_won": board.get_winner() == PlayerKind.Fox,
                    "turns": board.turn_count,
                    "seconds": duration,
                    "fox_cost": costs[PlayerKind.Fox],
                    "hounds_cost": costs[PlayerKind.Hounds],
                }
            )

        fox_total = SideResourceCost()
        hounds_total = SideResourceCost()
        for game in games:
            fold_side_cost(fox_total, game["fox_cost"])
            fold_side_cost(hounds_total, game["hounds_cost"])
        turns = [game["turns"] for game in games]
        complete = fox_total.llm_usage_complete and hounds_total.llm_usage_complete
        result = RunResult(
            schema_version=2,
            run_id=run_id,
            configuration=Configuration(board_size=board_size, fox=fox_config, hounds=hounds_config, games=n_runs),
            outcome=Outcome(
                fox_wins=sum(1 for game in games if game["fox_won"]),
                avg_turns=statistics.fmean(turns),
                turn_std=statistics.pstdev(turns),
            ),
            resource_cost=ResourceCost(
                llm_tokens_in=(fox_total.llm_tokens_in or 0) + (hounds_total.llm_tokens_in or 0) if complete else None,
                llm_tokens_out=(fox_total.llm_tokens_out or 0) + (hounds_total.llm_tokens_out or 0)
                if complete
                else None,
                llm_requests=(fox_total.llm_requests or 0) + (hounds_total.llm_requests or 0),
                llm_usage_complete=complete,
                minimax_nodes=fox_total.minimax_nodes + hounds_total.minimax_nodes,
                total_seconds=sum(game["seconds"] for game in games),
                fox=fox_total,
                hounds=hounds_total,
            ),
        )
        with open(log_path, "a", encoding="utf-8") as fp:
            fp.write(result.model_dump_json() + "\n")


def main():
    timestamp = datetime.now()
    # players = [
    #     RandomPlayer(),
    #     MinimaxPlayer(depth=1),
    #     MinimaxPlayer(depth=2),
    #     MinimaxPlayer(depth=4),
    #     MinimaxPlayer(depth=4),
    # ]
    # for fox in players:
    # for hounds in players:
    # run_games(timestamp, fox, hounds, board_sizes=[8], n_runs=20)

    fox = LLMPlayer.load(
        "Local",
        "Gemma4-12B",
        LLMPlayerReasoning.Direct,
        LLMPlayerContext.OnlyCurrentState,
    )
    hounds = MinimaxPlayer(depth=4)

    run_games(timestamp, fox, hounds, board_sizes=[8], n_runs=20)


if __name__ == "__main__":
    main()
