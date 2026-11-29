"""Deterministic Grid World with limited energy."""
from __future__ import annotations

Action = int
State = tuple[int, int, int]  # x, y, energy
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTION_NAMES = {UP: "UP", DOWN: "DOWN", LEFT: "LEFT", RIGHT: "RIGHT"}


class GridWorld:
    def __init__(self, max_energy=12, move_cost=1, recharge_amount=5, max_steps=100):
        self.width = self.height = 7
        self.start, self.goal = (0, 0), (6, 6)
        self.walls = {(1, 1), (1, 2), (3, 1), (3, 2), (5, 4), (2, 5)}
        self.traps = {(2, 2), (4, 3), (5, 5)}
        self.recharge_tiles = {(2, 0), (4, 2), (4, 5)}
        self.max_energy = max_energy
        self.move_cost = move_cost
        self.recharge_amount = recharge_amount
        self.max_steps = max_steps
        self.reset()

    def reset(self, seed=None) -> State:
        self.position = self.start
        self.energy = self.max_energy
        self.steps = 0
        self.done = False
        return self._state()

    def _state(self) -> State:
        return (*self.position, self.energy)

    def step(self, action: Action) -> tuple[State, float, bool, dict]:
        if self.done:
            raise RuntimeError("Episode finished; call reset() before step().")
        if action not in ACTION_NAMES:
            raise ValueError("Action must be 0 (UP), 1 (DOWN), 2 (LEFT) or 3 (RIGHT).")

        self.steps += 1
        dxdy = {UP: (0, -1), DOWN: (0, 1), LEFT: (-1, 0), RIGHT: (1, 0)}
        dx, dy = dxdy[action]
        x, y = self.position
        destination = (x + dx, y + dy)
        nx, ny = destination

        info = {"success": False, "reason": None, "invalid_move": False,
                "entered_trap": False, "recharged": False, "energy_used": 0}
        invalid = (nx < 0 or nx >= self.width or ny < 0 or ny >= self.height
                   or destination in self.walls)

        if invalid:
            reward = -5.0
            info["invalid_move"] = True
            # Invalid attempts are penalized but do not consume movement energy.
        else:
            self.position = destination
            self.energy -= self.move_cost
            info["energy_used"] = self.move_cost
            reward = -1.0

            # Terminal outcomes take priority over recharging.
            if destination in self.traps:
                reward, self.done = -30.0, True
                info["entered_trap"], info["reason"] = True, "trap"
            elif destination == self.goal:
                reward, self.done = 100.0, True
                info["success"], info["reason"] = True, "goal"
            elif self.energy <= 0:
                reward, self.done = -50.0, True
                info["reason"] = "energy_depleted"
            elif destination in self.recharge_tiles:
                old_energy = self.energy
                self.energy = min(self.max_energy, self.energy + self.recharge_amount)
                info["recharged"] = self.energy > old_energy

        if not self.done and self.steps >= self.max_steps:
            self.done = True
            info["reason"] = "max_steps"
        return self._state(), reward, self.done, info

    def render(self) -> str:
        rows = []
        for y in range(self.height):
            row = []
            for x in range(self.width):
                p = (x, y)
                if p == self.position: symbol = "A"
                elif p == self.start: symbol = "S"
                elif p == self.goal: symbol = "G"
                elif p in self.walls: symbol = "#"
                elif p in self.traps: symbol = "T"
                elif p in self.recharge_tiles: symbol = "R"
                else: symbol = "."
                row.append(symbol)
            rows.append(" ".join(row))
        return "\n".join(rows)
