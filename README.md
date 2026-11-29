# Grid World – Reinforcement Learning

Projekt z przedmiotu „Uczenie się ze wzmocnieniem”.

## Temat
Agent uczący się optymalnej nawigacji w środowisku Grid World z ograniczonym zasobem energii.

## Założenia
Agent porusza się po siatce, unika przeszkód i pułapek, zarządza energią oraz stara się dotrzeć do celu. Planowany algorytm: tablicowy Q-learning.

## Struktura
- `src/` – kod środowiska i agentów (do uzupełnienia)
- `experiments/` – skrypty eksperymentalne (do uzupełnienia)
- `report/` – raport projektowy LaTeX
- `results/` – wyniki eksperymentów
- `report.tex`, `article_style.tex` – źródła raportu

## Planowane rozszerzenia
- implementacja środowiska Grid World,
- agent losowy jako baseline,
- agent Q-learning,
- porównanie na kilku mapach i analiza wyników.

# Reinforcement Learning Grid World

Initial E2 version: deterministic 7x7 Grid World with limited energy, walls,
traps, recharge tiles and a random-agent baseline.

## Requirements
- Python 3.10+
- No third-party packages for this version.

## Run from the repository root
```bash
python src/main.py
```

Optional arguments:
```bash
python src/main.py --episodes 500 --seed 123
```

Results are saved to `results/baseline_results.csv`.

## Rules
- Actions: up, down, left, right.
- Every legal move costs one energy point.
- On a recharge tile, energy is restored after paying the movement cost,
  up to the maximum energy level.
- Entering a trap or reaching the goal ends the episode.
- Invalid moves (outside the map or into a wall) are penalized, do not move
  the agent and do not consume energy.
- Energy depletion and the maximum step count also end an episode.

## Structure
- `src/environment.py` – environment
- `src/agents.py` – random baseline agent
- `src/main.py` – experiment runner and CSV export
- `results/` – experiment results
- `report/` – report files
