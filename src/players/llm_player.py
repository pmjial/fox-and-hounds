from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum, auto
from typing import Self, TypeVar, override

from openai import OpenAI
from pydantic import BaseModel, Field, create_model

from board import Board, Move, PlayerKind, Pos
from config import Config, ModelConfig

from .base_player import BasePlayer

T = TypeVar("T", bound=type[BaseModel])


class LLMPlayerReasoning(StrEnum):
    Direct = auto()
    CoT = auto()


class LLMPlayerContext(StrEnum):
    OnlyCurrentState = auto()
    FullStateHistory = auto()


class LLMPlayerHistoryRecord(BaseModel):
    kind: PlayerKind
    move: Move
    turn: int
    analysis: str | None


def decision_model(move_count: int):
    """
    Dynamically create a "Decision" to guarantee the model return a legal move.
    """

    if move_count < 1:
        raise ValueError("invalid argument: move_count must be >= 1")

    return create_model(
        "Decision",
        move_id=(int, Field(ge=1, le=max(move_count, 1))),
    )


class Analysis(BaseModel):
    full_text: str
    one_sentence_summary: str


@dataclass
class Usage:
    requests: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    complete: bool = True


class LLMPlayer(BasePlayer):
    def __init__(
        self,
        model_cfg: ModelConfig,
        reasoning: LLMPlayerReasoning,
        context: LLMPlayerContext,
        *,
        timeout: float = 120.0,
    ):
        self.model_cfg = model_cfg
        self.reasoning = reasoning
        self.context = context
        self.connection_id: str | None = None
        self.usage = Usage()
        self.history: list[LLMPlayerHistoryRecord] = []
        super().__init__()
        self.client: OpenAI = OpenAI(
            base_url=model_cfg.conn.base_url,
            api_key=model_cfg.conn.api_key.get_secret_value(),
        )
        self.timeout: float = timeout

    def _build_system_prompt(self, board: Board) -> str:
        return f"""
You are an expert strategist specializing in the game of "Fox and Hounds"

--- BOARD COORDINATES ---

- The board is indexed from 0 to {board.edge}.
- (0, 0) is the BOTTOM-LEFT corner.
- Row index (r) increases upwards (0 is bottom row, {board.edge} is top row).
- Column index (c) increases to the right (0 is leftmost, {board.edge} is rightmost).
- Positions and moves use (x, y) = (column, row).

--- GAME RULES ---

1. Board contains 1 fox and {len(board.hounds_pos)} hounds. One hound moves per hounds turn.
2. NO CAPTURING OR JUMPING: Pieces never jump over each other and never capture. They only block fields.
3. MOVEMENT:
    - FOX (F): Can move 1 step diagonally in ANY of the 4 directions (up-left, up-right, bottom-left, bottom-right).
    - HOUND (H): Can move ONLY diagonally DOWN (y - 1). Hounds DON'T move backward.
4. WIN CONDITIONS:
    - FOX (F): wins if it reaches Row {board.edge} OR slips past all hounds (its y coordinate is greater than every hound's).
    - HOUND (H): win if they completely surround the fox so it has no legal moves left on its turn.
        """

    def _build_board_state(self, board: Board) -> str:
        legal_moves_text = ""
        legal_moves = board.get_legal_moves()
        id = 1
        match board.current_turn:
            case PlayerKind.Fox:
                for _, move_to in legal_moves:
                    legal_moves_text += f"{id}. {move_to}\n"
                    id += 1
            case PlayerKind.Hounds:
                hound_moves_map: dict[Pos, list[Pos]] = defaultdict(list)
                for move_from, move_to in legal_moves:
                    hound_moves_map[move_from].append(move_to)

                for move_from, moves_to in hound_moves_map.items():
                    legal_moves_text += f"Hound at {move_from} can move to:\n"
                    for move_to in moves_to:
                        legal_moves_text += f"  {id}. {move_to}\n"
                        id += 1

        return f"""--- CURRENT BOARD STATE ---
TURN: {board.turn_count}
YOU PLAY AS: {board.current_turn.name}
FOX POSITION: {board.fox_pos}
HOUNDS POSITIONS: {board.hounds_pos}

LEGAL MOVES:
{legal_moves_text}

BOARD:
{board.to_ascii()}
        """

    def _call(self, user_prompt: str, board: Board, structured_output_class: T) -> T:
        messages = [{"role": "system", "content": self._build_system_prompt(board)}]
        for record in self.history:
            content = f"Turn {record.turn}: {record.kind.name} moved from {record.move[0]} to {record.move[1]}."
            if record.analysis:
                content += f" Thought process: {record.analysis}"
            messages.append({"role": "user", "content": content})
        messages.append({"role": "user", "content": user_prompt})

        self.usage.requests += 1
        response = self.client.chat.completions.parse(
            model=self.model_cfg.name,
            messages=messages,
            temperature=self.model_cfg.conn.temperature,
            response_format=structured_output_class,
            timeout=self.model_cfg.conn.timeout,
            reasoning_effort="none",
        )

        if response.usage is None:
            self.usage.complete = False
        else:
            self.usage.tokens_in += response.usage.prompt_tokens
            self.usage.tokens_out += response.usage.completion_tokens
        if not (message_parsed := response.choices[0].message.parsed):
            raise ValueError(f"{self.model_cfg.name} returned an invalid message shape")

        return message_parsed

    def _call_decision(self, board: Board, analysis: str | None) -> Move:
        user_prompt = ""
        if analysis:
            user_prompt += f"""A war counsellor has analyzed the game and sent you his report.
Use it to gain an edge over your uninformed opponent.

--- STRATEGIES ---
{analysis}

            """

        user_prompt += f"""You MUST choose ONE legal move from the list below.
{self._build_board_state(board)}

--- YOUR TASK ---

You must perform your turn and decide on the move that will give you the best advantage.
        """

        Decision = decision_model(len(board.get_legal_moves()))
        decision = self._call(user_prompt, board, Decision)
        return board.get_legal_moves()[decision.move_id - 1]

    def _call_analysis(self, board: Board) -> str:
        user_prompt = f"""Play the role of a war counsellor, analyze current board state and predict
your opponents moves and your responses to them a few turns in the future.

{self._build_board_state(board)}
        """

        analysis = self._call(user_prompt, board, Analysis)
        self.move_explanation = analysis.one_sentence_summary
        return analysis.full_text

    @classmethod
    def load(
        cls,
        conn_name: str,
        model_name: str,
        reasoning: LLMPlayerReasoning,
        context: LLMPlayerContext,
        file: str = "config.json",
    ) -> Self:
        config = Config.load(file)
        if not (conn := config.get(conn_name)):
            raise ValueError(f"No such key {conn_name} in {file}")
        player = cls(ModelConfig(name=model_name, conn=conn), reasoning, context)
        player.connection_id = conn_name
        return player

    @override
    def get_move(self, board: Board) -> Move:
        self.usage = Usage()

        analysis = None
        if self.reasoning == LLMPlayerReasoning.CoT:
            analysis = self._call_analysis(board)

        if self.context == LLMPlayerContext.FullStateHistory:
            if board.last_move is None or board.previous_turn is None:
                self.history.clear()
            else:
                self.history.append(
                    LLMPlayerHistoryRecord(
                        kind=board.previous_turn,
                        move=board.last_move,
                        turn=board.turn_count - 1,
                        analysis=None,
                    )
                )

        move = self._call_decision(board, analysis)

        if self.context == LLMPlayerContext.FullStateHistory:
            self.history.append(
                LLMPlayerHistoryRecord(
                    kind=board.current_turn,
                    move=move,
                    turn=board.turn_count,
                    analysis=self.move_explanation,
                )
            )

        return move
