import chess
import random

piece_values = {
    'p': 1,
    'n': 3,
    'b': 3,
    'r': 5,
    'q': 9,
    'k': 0
}

class ChessEnv:
    
    def __init__(self):
        self.board = chess.Board()

    def reset(self): 
        self.board.reset()
        return self.board
    
    def step(self,move):
        reward = -0.01
        done = False
        # Agent's turn
        captured_piece = self.board.piece_at(move.to_square)
        self.board.push(move)
        if captured_piece is not None:
            reward += piece_values[captured_piece.symbol().lower()]

        if self.board.is_game_over(claim_draw=True):
            return self._handle_game_over(reward)
        
        # oponennt turn
        legal_op_moves = list(self.board.legal_moves)
        best_value = -1
        best_moves = []
        for move in legal_op_moves:
            captured_piece = self.board.piece_at(move.to_square)
            value = piece_values[captured_piece.symbol().lower()] if captured_piece else 0
            if value > best_value:
                best_value = value
                best_moves = [move]
            elif value == best_value:
                best_moves.append(move)

        op_move = random.choice(best_moves) if best_moves else random.choice(legal_op_moves)
        captured_piece = self.board.piece_at(op_move.to_square)
        self.board.push(op_move)
        if captured_piece is not None:
            reward -= piece_values[captured_piece.symbol().lower()]

        if self.board.is_game_over(claim_draw=True):
            return self._handle_game_over(reward)
        
        return self.board, reward, done



    def _handle_game_over(self,reward):
        outcome = self.board.outcome(claim_draw=True)
        done = True
        if outcome.winner is None:
            reward = -5
        elif outcome.winner ==chess.WHITE:
            reward +=10
        else:
            reward -=10
        
        return self.board,reward,done
    



    def render(self):
        print(self.board)

    # def get_reward(self,done):
    #     if not done: 
    #         return 0
    #     result = self.board.result
    #     if result == "1-0":
    #         return 1
    #     if result == "0-1":
    #         return -1
    #     else:   
    #         return 0
