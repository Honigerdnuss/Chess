import chess
import random
piece_values = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP : 3,
    chess.ROOK : 5,
    chess.QUEEN: 9,
    chess.KING: 0
}

class mini_env:
    def __init__(self):
        self.board = chess.Board(None)
        self.max_moves = 120
        self.move_count = 0
        self.wins = 0
        self.losses = 0
        self.draws = 0
        self.episode = 0

    def reset(self):

        if random.random() < 0.3:
            self.board = self._create_endgame_position()
        else:
            self.board = self._create_initial_board()

        self.move_count = 0
        self.episode += 1
        return self.board
    
    def _create_initial_board(self):
        board = chess.Board(None)
        board.set_piece_at (chess.A5, chess.Piece(chess.ROOK,chess.BLACK))
        board.set_piece_at (chess.B5, chess.Piece(chess.KNIGHT,chess.BLACK))
        board.set_piece_at (chess.C5, chess.Piece(chess.BISHOP,chess.BLACK))
        board.set_piece_at (chess.D5, chess.Piece(chess.QUEEN,chess.BLACK))
        board.set_piece_at (chess.E5, chess.Piece(chess.KING,chess.BLACK))
        for file in range(5):
            square = chess.square(file, 3)
            board.set_piece_at(square, chess.Piece(chess.PAWN, chess.BLACK))
        for file in range (5):
            square = chess.square (file, 1)
            board.set_piece_at(square, chess.Piece(chess.PAWN, chess.WHITE))

        board.set_piece_at(chess.A1, chess.Piece(chess.ROOK, chess.WHITE))    
        board.set_piece_at(chess.B1, chess.Piece(chess.KNIGHT, chess.WHITE))
        board.set_piece_at(chess.C1, chess.Piece(chess.BISHOP, chess.WHITE))
        board.set_piece_at(chess.D1, chess.Piece(chess.QUEEN, chess.WHITE))
        board.set_piece_at(chess.E1, chess.Piece(chess.KING, chess.WHITE))
        board.turn = chess.WHITE
        return board
    
    def step(self ,move):
        reward = -0.01
        done = False
        self.move_count += 1
        captured_piece = self.board.piece_at(move.to_square)
        self.board.push(move)
        if self.board.is_check():
            reward += 1
        # if self.board.is_checkmate():
        #     reward += 100
        if captured_piece:
            reward += piece_values[captured_piece.piece_type] * 2
        if self.board.is_game_over():
            return self._handle_game_over(reward)
        
        op_move = self._choose_op_move()
        if op_move is None:
            return self._handle_game_over(reward)
        captured_piece = self.board.piece_at(op_move.to_square)
        self.board.push(op_move)
        if captured_piece:
            reward -= piece_values[captured_piece.piece_type] * 2
        if self.board.is_game_over():
            return self._handle_game_over(reward)
        if self.move_count >= self.max_moves:
            done = True
            reward -= 15
            self.draws += 1
        return self.board, reward, done
    
    def _choose_op_move(self):
        legal_moves = list(self.board.legal_moves)
        if self.episode < 600:
            return random.choice(legal_moves)
        elif self.episode < 1500:
            return self._minimax_root(1)
        else: return self._minimax_root(2)

    def _minimax_root(self,depth):
       legal_moves = list(self.board.legal_moves)
       if not legal_moves:
            return None
       best_move = None
       best_value = float("inf")
       for move in legal_moves:

            self.board.push(move)
            value = self._minimax(depth - 1, True)
            self.board.pop()

            if value < best_value:
                best_value = value
                best_move = move
            if best_move is None:
                best_move = random.choice(legal_moves)
            return best_move
    def _minimax(self,depth,maximaizing):
        if depth == 0 or self.board.is_game_over():
            return self._evaluate_board()
        if maximaizing:
            max_eval = float("inf")
            for move in self.board.legal_moves:
                self.board.push(move)
                eval = self._minimax(depth - 1, False)
                self.board.pop()
                max_eval = max(max_eval, eval)
            return max_eval
        else:
            min_eval = float("inf")
            for move in self.board.legal_moves:
                self.board.push(move)
                eval = self._minimax(depth - 1, True)
                self.board.pop()
                min_eval = min(min_eval, eval)
            return min_eval
        
    def _evaluate_board(self):
        value = 0
        for square in chess.SQUARES:
            piece = self.board.piece_at(square)
            if piece: 
                piece_value = piece_values[piece.piece_type]
                if piece.color == chess.WHITE:
                    value += piece_value
                else: 
                    value -= piece_value
        return value
       
    
    def _handle_game_over(self,reward):
        done = True
        outcome = self.board.outcome()
        if outcome.winner == chess.WHITE:
            self.wins += 1
            reward += 100
        elif outcome.winner == chess.BLACK:
            self.losses += 1
            reward -= 100
        else:
            self.draws += 1
            reward -= 15
        return self.board, reward, done 
    
    def print_stats(self):
        total = self.wins + self.losses +self.draws
        if total == 0:
            return
        print(f"Wins: {self.wins} | Losses: {self.losses} | Draws: {self.draws}")
        print(f"Win rate: {self.wins / total:.2f}")
    
    def _create_endgame_position(self):
#for easy situations so the agent would learn winning methods
        board = chess.Board(None)
        board.set_piece_at(chess.E1, chess.Piece(chess.KING, chess.WHITE))
        board.set_piece_at(chess.D3, chess.Piece(chess.QUEEN, chess.WHITE))
        board.set_piece_at(chess.A5, chess.Piece(chess.KING, chess.BLACK))
        board.turn = chess.WHITE

        return board