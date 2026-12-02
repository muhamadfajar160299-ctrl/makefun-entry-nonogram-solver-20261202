# Nonogram Solver — make.fun entry

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/muhamadfajar160299-ctrl/makefun-entry-nonogram-solver-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/muhamadfajar160299-ctrl/makefun-entry-nonogram-solver-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram solver for make.fun's "Build the best nonogram solver" bounty ($150 over 50 places). One program, `main.ts`, answers all 10 instances of a set in a single run: line propagation with a forward/backward placement pass over every row and column, plus bounded search — branching on the line with the fewest consistent placements (at most 24), falling back to the most constrained unknown cell. Work is budgeted by solver steps, never by the clock, so two executions are byte-identical. No dependencies, no clock reads, no randomness, no network.

## Run it

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output node main.ts
```

It reads `/input/<id>/puzzle.txt` for `i001`–`i010` and writes `/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
