import chess
import random

piece_values = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0
}

class ChessEnv:
    
    def __init__(self):
        self.board = chess.Board()
        self.max_moves = 120
        self.move_count = 0
        self.wins = 0
        self.losses = 0
        self.draws = 0
        self.episode = 0
    

    def reset(self): 
        self.board.reset()
        self.move_count = 0
        return self.board
    
    def step(self,move):
        reward = 0
        done = False
        self.move_count +=1
        
            
        
        reward = -0.01
        # Agent's turn
        captured_piece = self.board.piece_at(move.to_square)
        self.board.push(move)
        if self.board.is_check():
            reward += 0.5
        if captured_piece is not None:
            reward += piece_values[captured_piece.piece_type] 

        if self.board.is_game_over(claim_draw=True):
            return self._handle_game_over(reward)
        
        # oponennt turn
        depth = self._get_depth()
        if depth == 0:
            op_move = random.choice(list(self.board.legal_moves))
        else:
            op_move = self._minimax_root(depth)
        captured_piece = self.board.piece_at(op_move.to_square)
        self.board.push(op_move)

        if captured_piece is not None:
            reward -= piece_values[captured_piece.piece_type] 

        if self.board.is_game_over(claim_draw=True):
            return self._handle_game_over(reward)
        
        if self.move_count >= self.max_moves:
            done = True
            reward -= 10
            self.draws += 1
        
        return self.board, reward, done
    def _get_depth(self):
        if self.episode < 600:
            return 0
        elif self.episode < 1500:
            return 1
        else: 
            return 2

    def _minimax_root(self, depth):
        best_move = None
        best_value = float("inf")
        for move in self.board.legal_moves:
            self.board.push(move)
            value = self._minimax(depth -1, True)
            self.board.pop()
            if value < best_value:
                best_value = value
                best_move = move
        return best_move
    
    def _minimax(self, depth, is_maximizing):
        if depth == 0 or self.board.is_game_over():
            return self._evaluate_board()
        if is_maximizing:
            max_evaluation = float("-inf")
            for move in self.board.legal_moves:
                self.board.push(move)
                evaluation = self._minimax(depth - 1, False)
                self.board.pop()
                max_evaluation = max(max_evaluation, evaluation)
            return max_evaluation
        else: 
            min_evaluation = float("inf")
            for move in self.board.legal_moves:
                self.board.push(move)
                evaluation = self._minimax(depth-1, True)
                self.board.pop()
                min_evaluation = min(min_evaluation, evaluation)
            return min_evaluation
    
    def _evaluate_board(self):
        value = 0
        for piece_type in piece_values:
            value += len(self.board.pieces(piece_type, chess.WHITE)) * piece_values[piece_type]
            value -= len(self.board.pieces(piece_type, chess.BLACK)) * piece_values[piece_type]
        return value


    def _handle_game_over(self,reward):
        outcome = self.board.outcome(claim_draw=True)
        done = True
        
        if outcome.winner == chess.WHITE:
            self.wins += 1
            reward += 20
            
        elif outcome.winner == chess.BLACK:
            reward -= 20
            self.losses += 1
        else:
            reward -= 10
            self.draws += 1
        
        return self.board,reward,done
    



    def print_stats(self):
        total = self.wins + self.losses + self.draws
        if total == 0:
            return
        print(f"Wins: {self.wins} | Losses: {self.losses} | Draws: {self.draws}")
        print(f"Win rate: {self.wins / total:.2f}")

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
