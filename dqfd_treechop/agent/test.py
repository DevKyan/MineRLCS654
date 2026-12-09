
from DQfD_agent import Agent_DQN, CHALLENGE_NAME

import argparse
import gym
import minerl


def parse_args():
    parser = argparse.ArgumentParser(description="MineRL Treechop DQfD")
    parser.add_argument("--resume", default=None,
                        help="run dir or checkpoint dir to resume (e.g. Tree_Chop/runs/t1)")
    parser.add_argument("--run_name", default="t1", help="folder name under Tree_Chop/runs/")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test_dqn", action="store_true", help="evaluate trained weights instead of training")
    parser.add_argument("--weights", default=None,
                        help="weights .pt file, or a run/checkpoint dir (with --test_dqn)")
    parser.add_argument("--episodes", type=int, default=5, help="evaluation episodes")
    parser.add_argument("--eval_epsilon", type=float, default=0.05)
    return parser.parse_args()


def main():
    args = parse_args()

    # stock MineRL envs are already 64 x 64, matching the expert recordings and the DQN input
    env = gym.make(CHALLENGE_NAME)

    try:
        if args.test_dqn:
            if args.weights is None:
                raise SystemExit("--test_dqn needs --weights")
            agent = Agent_DQN(env, args)   # loads args.weights
            agent.evaluate(episodes=args.episodes, epsilon=args.eval_epsilon)
            return

        agent = Agent_DQN(env, args)
        if args.resume:
            agent.load_checkpoint(args.resume)

        agent.all_training()
    finally:
        env.close()


if __name__ == "__main__":
    main()
