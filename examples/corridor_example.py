"""Run the corridor example computations."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from absorption_invariance import (
    absorption_probabilities,
    alpha_deform,
    condition_number,
    corridor_chain,
    mean_steps,
    variance_steps,
    verify_invariance,
)


FIELDNAMES = [
    "self_loops",
    "alpha",
    "t1",
    "t2",
    "t3",
    "v1",
    "v2",
    "v3",
    "B_1L",
    "cond_I_minus_Q",
    "max_err",
]


def _format_number(value: float) -> str:
    return f"{value:.10g}"


def _format_self_loops(self_loops: tuple[float, float, float]) -> str:
    return "(" + ", ".join(_format_number(value) for value in self_loops) + ")"


def _build_rows(theta: float) -> list[dict[str, float | str]]:
    loop_configs = [
        (0.2, 0.2, 0.2),
        (0.1, 0.3, 0.0),
    ]
    alphas = [0.0, 0.5, 1.0]

    rows: list[dict[str, float | str]] = []
    for self_loops in loop_configs:
        Q, R = corridor_chain(theta=theta, self_loops=self_loops)
        for alpha in alphas:
            Q_alpha, R_alpha = alpha_deform(Q, R, alpha)
            t = mean_steps(Q_alpha)
            v = variance_steps(Q_alpha)
            B = absorption_probabilities(Q_alpha, R_alpha)
            _, max_err = verify_invariance(Q, R, [alpha])

            rows.append(
                {
                    "self_loops": _format_self_loops(self_loops),
                    "alpha": alpha,
                    "t1": float(t[0]),
                    "t2": float(t[1]),
                    "t3": float(t[2]),
                    "v1": float(v[0]),
                    "v2": float(v[1]),
                    "v3": float(v[2]),
                    "B_1L": float(B[0, 0]),
                    "cond_I_minus_Q": condition_number(Q_alpha),
                    "max_err": max_err,
                }
            )
    return rows


def _print_table(rows: list[dict[str, float | str]]) -> None:
    rendered_rows = [
        {
            key: value if isinstance(value, str) else _format_number(value)
            for key, value in row.items()
        }
        for row in rows
    ]
    widths = {
        key: max(len(key), *(len(str(row[key])) for row in rendered_rows))
        for key in FIELDNAMES
    }

    header = "  ".join(key.ljust(widths[key]) for key in FIELDNAMES)
    separator = "  ".join("-" * widths[key] for key in FIELDNAMES)
    print(header)
    print(separator)
    for row in rendered_rows:
        print("  ".join(str(row[key]).ljust(widths[key]) for key in FIELDNAMES))


def _write_csv(path: Path, rows: list[dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run corridor DTMC computations.")
    parser.add_argument("--theta", type=float, default=0.5, help="Corridor splitting parameter.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional CSV output path.")
    args = parser.parse_args()

    rows = _build_rows(theta=args.theta)
    _print_table(rows)

    if args.csv is not None:
        _write_csv(args.csv, rows)


if __name__ == "__main__":
    main()
