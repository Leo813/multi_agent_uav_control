"""Bounded, device-side approach and dwell summaries for comparison-v1."""

import math

import torch

from .controllers import HOLD_RADIUS, PRECISION_RADIUS


class Approach:
    """Keep per-row episode state across drains and aggregate completed flights by bin."""

    def __init__(self, n, device, scenario, radius):
        self.radius = radius
        bounds = scenario.horizontal_distance_range if scenario.mode == "radial" else None
        low, high = bounds or (0., 3.)
        count = 3 if (low, high) == (0., 3.) else 4
        self.edges = [low + (high - low) * i / count for i in range(count + 1)]
        self.bins = torch.tensor(self.edges[1:-1], device=device)
        self.start = torch.zeros(n, 3, device=device)
        self.stats = torch.zeros(n, 15, device=device, dtype=torch.float64)
        self.totals = None

    def reset(self, ids, goal, start):
        self.start[ids] = goal - start
        self.stats[ids] = 0
        self.stats[ids, 1] = torch.where(self.start[ids].norm(dim=1) < self.radius, 0., -1.).double()

    def measure(self, task, diag, raw, corrected, unsafe, speeds):
        distance = task.goal_distance
        (age, entry, duration, squared, run40, run25, best40, best25, inside, lin, ang, yaw,
         requests, corrections, violations) = self.stats.unbind(1)
        age.add_(1)
        entered = (entry < 0) & task.check
        entry[entered] = age[entered]
        reached = entry >= 0
        duration.add_(reached)
        squared.add_(distance.square() * reached)
        for radius, run, best in ((HOLD_RADIUS, run40, best40), (PRECISION_RADIUS, run25, best25)):
            run.add_(1).masked_fill_(distance >= radius, 0)
            torch.maximum(best, run, out=best)
        inside.add_(task.check)
        for total, speed in zip((lin, ang, yaw), speeds):
            total.add_(speed * task.check)
        requests.add_(raw)
        corrections.add_(corrected)
        violations.add_(unsafe)
        done = task.reset_buf.bool()
        xy = self.start[:, :2]
        horizontal = xy.norm(dim=1)
        angle = torch.atan2(xy[:, 1], xy[:, 0]).remainder(2 * math.pi)
        sector = (angle * (4 / math.pi)).long().clamp_max(7)
        band = torch.bucketize(horizontal, self.bins, right=True)
        index = band * 8 + sector
        failed = diag.outcomes["physical_failure"]
        dt = task.step_dt
        # Conditional means divide by arrivals or occupied samples, not by completions.
        self.fields = {
            "completed": torch.ones_like(age), "success": diag.success, "timeout": diag.outcomes["timeout_only"],
            "failure_before_entry": failed & ~reached, "failure_after_entry": failed & reached,
            "horizontal_m": horizontal, "azimuth_rad": angle, "height_delta_m": self.start[:, 2],
            "wind_x": task.wind_vel[:, 0], "wind_y": task.wind_vel[:, 1], "wind_speed": task.wind_vel.norm(dim=1),
            "minimum_m": diag.minimum, "start_inside": self.start.norm(dim=1) < self.radius,
            "arrived": reached, "entry_s": entry.clamp_min(0) * dt, "post_entry_s": duration * dt,
            "post_entry_rms_m": (squared / duration.clamp_min(1)).sqrt(),
            "hold40_s": best40 * dt,
            "hold25_s" if self.radius == PRECISION_RADIUS else "hold25_partial_s": best25 * dt,
            "occupied_steps": inside, "linear": lin, "angular": ang, "abs_yaw": yaw,
            "raw_steps": requests, "corrected_episodes": diag.had_correction,
            "correction_steps": corrections, "applied_violations": violations,
            "system_return": diag.system_return,
        }
        if self.radius not in (HOLD_RADIUS, PRECISION_RADIUS):
            self.fields["active_hold_s"] = diag.longest
        values = torch.stack(list(self.fields.values()), dim=1)
        if self.totals is None:
            self.totals = values.new_zeros(((len(self.edges) - 1) * 8, values.size(1)))
        self.totals.index_add_(0, index, values * done[:, None])

    def drain(self):
        if self.totals is None:
            return {}
        table = self.totals.cpu().reshape(len(self.edges) - 1, 8, -1)
        self.totals = None
        result = {}

        def emit(label, row):
            values = dict(zip(self.fields, row.tolist()))
            n = values["completed"]
            if not n:
                return
            for name, value in values.items():
                if name in ("completed", "success", "timeout", "failure_before_entry", "failure_after_entry",
                            "start_inside", "arrived", "occupied_steps", "raw_steps", "corrected_episodes",
                            "correction_steps", "applied_violations"):
                    result[f"approach/{label}/{name}"] = int(value)
                    continue
                denom = n
                if name in ("entry_s", "post_entry_s", "post_entry_rms_m"):
                    denom = values["arrived"]
                if name in ("linear", "angular", "abs_yaw"):
                    denom = values["occupied_steps"]
                if denom:
                    result[f"approach/{label}/{name}_mean"] = value / denom

        emit("all", table.sum((0, 1)))
        for j, row in enumerate(table.sum(0)):
            emit(f"sector{j}", row)
        for i, rows in enumerate(table):
            label = f"{self.edges[i]:g}-{self.edges[i+1]:g}m"
            emit(label, rows.sum(0))
            for j, row in enumerate(rows):
                emit(f"{label}/sector{j}", row)
        return result
