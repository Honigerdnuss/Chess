from bots import *
import simple_bot
import simple_nn
import imitation_learning
import monte_carlo_imitation

if __name__ == "__main__":
    #bot1 = RandomBot("RandomBot")
    bot1 = simple_bot.SimpleAlphaBetaBot("AlphaBetaBot", depth=2)
    #bot2 = imitation_learning.ImitationBot("policy_net.pt", name="ImitationBot")
    #bot2 = simple_nn.NeuralEvalBot("eval_net.pt", name="NeuralEvalBot", depth=2)
    #bot2 = monte_carlo_imitation.MonteCarloBot(model_path="policy_net.pt", simulations_per_move=5, top_n_moves=5)

    # # 3. Testspiel
    # result, board = play_game(neural_bot, random_bot)
    # print("Result:", result)
    # print(board)

    results = play_multiple_games(bot1, bot2, 100)

    print("Results:", results)