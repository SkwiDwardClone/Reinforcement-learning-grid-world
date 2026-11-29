
"""Evaluate a trained Q-learning agent on a selected map."""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from environment import GridWorld
from agents import QLearningAgent


def run_episode(env, agent, episode):
    state = env.reset()

    total_reward = 0.0
    energy_used = 0
    invalid_moves = 0
    traps = 0

    while True:
        action = agent.act(state, explore=False)

        state, reward, done, info = env.step(action)

        total_reward += reward
        energy_used += info["energy_used"]
        invalid_moves += int(info["invalid_move"])
        traps += int(info["entered_trap"])

        if done:
            return {
                "episode": episode,
                "success": int(info["success"]),
                "total_reward": round(total_reward, 2),
                "steps": env.steps,
                "energy_used": energy_used,
                "invalid_moves": invalid_moves,
                "traps": traps,
                "termination_reason": info["reason"],
            }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a Q-learning agent on a selected map."
    )

    parser.add_argument(
        "--map",
        type=int,
        choices=[1, 2, 3],
        default=1,
        help="Map difficulty: 1 (easy), 2 (medium), 3 (hard).",
    )
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--q-table", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.episodes <= 0:
        parser.error("--episodes must be greater than zero")

    # Use the Q-table and output file belonging to this map.
    if args.q_table is None:
        args.q_table = f"results/map{args.map}/q_table.json"

    if args.output is None:
        args.output = f"results/map{args.map}/evaluation.csv"

    q_path = (ROOT / args.q_table).resolve()

    if not q_path.exists():
        parser.error(
            f"Q-table not found: {q_path}. "
            f"Run train.py --map {args.map} first."
        )

    env = GridWorld(map_id=args.map)

    agent = QLearningAgent(seed=args.seed)
    agent.load(q_path)

    rows = [
        run_episode(env, agent, episode)
        for episode in range(1, args.episodes + 1)
    ]

    # Save evaluation results.
    output = (ROOT / args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)

    # Calculate evaluation metrics.
    success_rate = (
        sum(row["success"] for row in rows) / len(rows)
    )
    average_reward = (
        sum(row["total_reward"] for row in rows) / len(rows)
    )
    average_steps = (
        sum(row["steps"] for row in rows) / len(rows)
    )
    average_energy = (
        sum(row["energy_used"] for row in rows) / len(rows)
    )

    print(f"Map: {args.map} ({env.map_name})")
    print(f"Evaluation episodes: {len(rows)}")
    print(f"Success rate: {success_rate:.1%}")
    print(f"Average reward: {average_reward:.2f}")
    print(f"Average episode length: {average_steps:.2f}")
    print(f"Average energy used: {average_energy:.2f}")
    print(f"CSV saved to: {output}")


if __name__ == "__main__":
    main()
