"""Train a tabular Q-learning agent and save its learning history."""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from environment import GridWorld
from agents import QLearningAgent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="results/qlearning_training.csv")
    parser.add_argument("--q-table", default="results/q_table.json")
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be greater than zero")

    env = GridWorld()
    agent = QLearningAgent(seed=args.seed)
    rows = []

    for episode in range(1, args.episodes + 1):
        state = env.reset()
        total_reward = 0.0
        success = 0

        while True:
            action = agent.act(state, explore=True)
            next_state, reward, done, info = env.step(action)
            agent.learn(state, action, reward, next_state, done)
            total_reward += reward
            state = next_state

            if done:
                success = int(info["success"])
                break

        rows.append({
            "episode": episode,
            "epsilon": round(agent.epsilon, 5),
            "total_reward": round(total_reward, 2),
            "steps": env.steps,
            "success": success,
            "termination_reason": info["reason"],
        })
        agent.finish_episode()

    output = (ROOT / args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    q_path = (ROOT / args.q_table).resolve()
    q_path.parent.mkdir(parents=True, exist_ok=True)
    agent.save(q_path)

    recent = rows[-min(100, len(rows)):]
    recent_success = sum(row["success"] for row in recent) / len(recent)
    recent_reward = sum(row["total_reward"] for row in recent) / len(recent)

    print(f"Training episodes: {len(rows)}")
    print(f"Final epsilon: {agent.epsilon:.3f}")
    print(f"Success rate in last {len(recent)} episodes: {recent_success:.1%}")
    print(f"Average reward in last {len(recent)} episodes: {recent_reward:.2f}")
    print(f"Training CSV saved to: {output}")
    print(f"Q-table saved to: {q_path}")


if __name__ == "__main__":
    main()
