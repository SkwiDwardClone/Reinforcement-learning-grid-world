"""Run random-agent baseline episodes and export CSV results."""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from environment import GridWorld
from agents import RandomAgent


def run_episode(env, agent, seed):
    state = env.reset(seed=seed)
    agent.reset()
    total_reward = 0.0
    energy_used = invalid_moves = traps = 0
    while True:
        action = agent.act(state)
        state, reward, done, info = env.step(action)
        total_reward += reward
        energy_used += info["energy_used"]
        invalid_moves += int(info["invalid_move"])
        traps += int(info["entered_trap"])
        if done:
            return {
                "seed": seed,
                "success": int(info["success"]),
                "total_reward": round(total_reward, 2),
                "steps": env.steps,
                "energy_used": energy_used,
                "invalid_moves": invalid_moves,
                "traps": traps,
                "termination_reason": info["reason"],
            }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="results/baseline_results.csv")
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be greater than zero")

    env = GridWorld()
    agent = RandomAgent(seed=args.seed)
    rows = [run_episode(env, agent, args.seed + i) for i in range(args.episodes)]

    output = (ROOT / args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Episodes: {len(rows)}")
    print(f"Success rate: {sum(r['success'] for r in rows) / len(rows):.1%}")
    print(f"Average reward: {sum(r['total_reward'] for r in rows) / len(rows):.2f}")
    print(f"Average episode length: {sum(r['steps'] for r in rows) / len(rows):.2f}")
    print(f"Average energy used: {sum(r['energy_used'] for r in rows) / len(rows):.2f}")
    print(f"CSV saved to: {output}")


if __name__ == "__main__":
    main()
