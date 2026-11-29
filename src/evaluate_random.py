
"""Evaluate the RandomAgent on all three Grid World maps."""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from environment import GridWorld
from agents import RandomAgent


def run_episode(env, agent, episode):
    state = env.reset()
    total_reward = 0.0
    energy_used = 0
    invalid_moves = 0
    traps = 0

    while True:
        action = agent.act(state)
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
        description="Evaluate RandomAgent on all three maps."
    )
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.episodes <= 0:
        parser.error("--episodes must be greater than zero")

    summary = []

    for map_id in (1, 2, 3):
        env = GridWorld(map_id=map_id)
        agent = RandomAgent(seed=args.seed + map_id)

        rows = [
            run_episode(env, agent, episode)
            for episode in range(1, args.episodes + 1)
        ]

        output = ROOT / f"results/map{map_id}/random_evaluation.csv"
        output.parent.mkdir(parents=True, exist_ok=True)

        with output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0].keys())
            )
            writer.writeheader()
            writer.writerows(rows)

        success_rate = sum(r["success"] for r in rows) / len(rows)
        average_reward = sum(r["total_reward"] for r in rows) / len(rows)
        average_steps = sum(r["steps"] for r in rows) / len(rows)
        average_energy = sum(r["energy_used"] for r in rows) / len(rows)
        average_invalid = sum(r["invalid_moves"] for r in rows) / len(rows)
        total_traps = sum(r["traps"] for r in rows)

        summary.append({
            "map_id": map_id,
            "map_name": env.map_name,
            "episodes": args.episodes,
            "success_rate": round(success_rate * 100, 2),
            "average_reward": round(average_reward, 2),
            "average_steps": round(average_steps, 2),
            "average_energy_used": round(average_energy, 2),
            "average_invalid_moves": round(average_invalid, 2),
            "total_traps": total_traps,
        })

        print(f"\nMap: {map_id} ({env.map_name})")
        print(f"Episodes: {args.episodes}")
        print(f"Success rate: {success_rate:.1%}")
        print(f"Average reward: {average_reward:.2f}")
        print(f"Average episode length: {average_steps:.2f}")
        print(f"Average energy used: {average_energy:.2f}")
        print(f"Average invalid moves: {average_invalid:.2f}")
        print(f"Total traps entered: {total_traps}")
        print(f"CSV saved to: {output}")

    summary_path = ROOT / "results/random_baseline_summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(summary[0].keys())
        )
        writer.writeheader()
        writer.writerows(summary)

    print("\nAll maps evaluated.")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
