import os
import statistics
from datetime import datetime
from time import perf_counter
from uuid import uuid4

from pydantic import BaseModel

from board import Board, PlayerKind
from players import BasePlayer, LLMPlayer, LLMPlayerReasoning, MinimaxPlayer, RandomPlayer

RUNS_FOLDER_PATH = "./runs"


class PlayerConfig(BaseModel):
    kind: PlayerKind
    name: str | None
    depth: int | None
    heuristics: list[str] | None


class Configuration(BaseModel):
    board_size: int
    fox: PlayerConfig
    hounds: PlayerConfig
    games: int


class Outcome(BaseModel):
    fox_wins: int
    avg_turns: float
    turn_std: float


class ResourceCost(BaseModel):
    llm_tokens_in: int
    llm_tokens_out: int
    llm_requests: int
    minimax_nodes: int
    total_seconds: float


class RunResult(BaseModel):
    run_id: str
    configuration: Configuration
    outcome: Outcome
    resource_cost: ResourceCost | None


def get_minimax_player_depth(player: BasePlayer):
    if isinstance(player, MinimaxPlayer):
        return player.depth
    return None


def get_minimax_player_heuristics(player: BasePlayer):
    if isinstance(player, MinimaxPlayer):
        return [str(item) for item in player.heuristics]
    return None


def get_llm_player_model_name(player: BasePlayer):
    if isinstance(player, LLMPlayer):
        return player.model_cfg.name
    return None


def get_player_name(player: BasePlayer):
    if isinstance(player, MinimaxPlayer):
        return f"minimax_d{player.depth}"

    if isinstance(player, LLMPlayer):
        return f"llm_{get_llm_player_model_name(player)}"

    if isinstance(player, RandomPlayer):
        return "random"

    return "unknown"


def run_games(
    timestamp: datetime,
    fox: BasePlayer,
    hounds: BasePlayer,
    *,
    board_sizes: list[int],
    n_runs: int = 10,
):
    if not os.path.exists(RUNS_FOLDER_PATH):
        os.mkdir(RUNS_FOLDER_PATH)

    run_id = uuid4()
    timestamp_str = timestamp.strftime("%Y%m%d%H%M%S")

    for board_size in board_sizes:
        turns = []
        duration_times = []
        fox_wins = 0
        total_nodes = 0

        for _ in range(n_runs):
            game_nodes = 0
            start_s = perf_counter()
            board = Board(board_size)
            while not board.get_winner():
                turn = board.current_turn
                player = fox if turn == PlayerKind.Fox else hounds
                move = player.get_move(board.clone())
                _ = board.make_move(move)

                if isinstance(player, MinimaxPlayer):
                    game_nodes += player.nodes
            elapsed_s = perf_counter() - start_s

            if board.get_winner() == PlayerKind.Fox:
                fox_wins += 1
            turns.append(board.turn_count)
            duration_times.append(elapsed_s)
            total_nodes += game_nodes

        avg_turns = sum(turns) / len(turns) if turns else 0.0
        turn_std = statistics.stdev(turns) if len(turns) > 1 else 0.0

        games_result = RunResult(
            run_id=str(run_id),
            configuration=Configuration(
                board_size=board_size,
                fox=PlayerConfig(
                    kind=PlayerKind.Fox,
                    name=get_llm_player_model_name(fox),
                    depth=get_minimax_player_depth(fox),
                    heuristics=get_minimax_player_heuristics(fox),
                ),
                hounds=PlayerConfig(
                    kind=PlayerKind.Hounds,
                    name=get_llm_player_model_name(hounds),
                    depth=get_minimax_player_depth(hounds),
                    heuristics=get_minimax_player_heuristics(hounds),
                ),
                games=n_runs,
            ),
            outcome=Outcome(
                fox_wins=fox_wins,
                avg_turns=avg_turns,
                turn_std=turn_std,
            ),
            resource_cost=ResourceCost(
                llm_tokens_in=0,
                llm_tokens_out=0,
                llm_requests=0,
                minimax_nodes=total_nodes,
                total_seconds=sum(duration_times),
            ),
        )

        file_id = f"{timestamp_str}.jsonl"
        log_path = os.path.join(RUNS_FOLDER_PATH, file_id)
        with open(log_path, "a") as fp:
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
