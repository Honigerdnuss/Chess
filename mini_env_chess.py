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
        self.max_moves = 40
        self.move_count = 0
        self.wins = 0
        self.losses = 0
        self.draws = 0

    def reset(self):
        self.board = self._create_initial_board()
        self.move_count = 0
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
        if captured_piece:
            reward += piece_values[captured_piece.piece_type]
        if self.board.is_game_over():
            return self._handle_game_over(reward)
        
        op_move = random.choice(list(self.board.legal_moves))
        captured_piece = self.board.piece_at(op_move.to_square)
        self.boar.push(op_move)
        if captured_piece:
            reward -= piece_values[captured_piece.piece_type]
        if self.board.is_game_over():
            return self._handle_game_over(reward)
        if self.move_count >= self.max_moves:
            done = True
            reward -= 10
            self.draws += 1
        return self.board, reward, done
    
    def _handle_game_over(self,reward):
        done = True
        outcome = self.board.outcome
        if outcome.winner == chess.WHITE:
            self.wins += 1
            reward += 20
        elif outcome.winner == chess.BLACK:
            self.losses += 1
            reward -= 20
        else:
            self.draws += 1
            reward -= 10
        return self.board, reward, done 
    
    def print_stats(self):
        total = self.wins + self.losses +self.draws
        if total == 0:
            return
        print(f"Wins: {self.wins} | Losses: {self.losses} | Draws: {self.draws}")
        print(f"Win rate: {self.wins / total:.2f}")
    
    