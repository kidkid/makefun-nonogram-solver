# Nonogram solver — make.fun bounty entry

A from-scratch nonogram (paint-by-numbers) solver in a single `main.ts`
(Node 22, no dependencies), built for make.fun's
“Build the best nonogram solver, 2 December 2026” bounty.

## How it works

- **Exact line solving** by dynamic programming over block placements:
  forward/backward feasibility tables give, for every cell, whether it can
  be filled or empty in any consistent placement; cells forced in all
  placements are fixed. The DP also counts consistent placements (capped)
  for the search heuristic. The line solver is verified against
  brute-force enumeration on thousands of random small lines.
- **Propagation** to a fixed point over all rows and columns, with a queue
  that only re-solves lines crossed by a cell that just changed.
- **Depth-first search** when propagation stalls: branch on the line with
  the fewest consistent placements, and on the unknown cell in it whose
  filled-fraction is closest to one half (optionally refined by one-step
  probing lookahead, off by default). Search is budgeted by counting line
  solves, never by the wall clock, so two runs on the same input write
  byte-identical output.
- **Work budgets** (deterministic): a per-puzzle cap and a global cap on
  line solves, so the whole 10-puzzle set finishes well inside the 60 s
  wall. A puzzle that runs out of budget still gets a well-formed grid
  (unknowns written as `.`), so every instance is answered in format.

## Local score (practice set)

`node main.ts` with `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` pointing at
the kit's `practice/input` solves 5 of 10 practice instances
(i001–i004, i006) — 500,000 of 1,000,000, above the house baseline
(line-guess 1.0.0, 200,000) — in ~20 s on this machine.

## Layout

- `main.ts` — the whole solver (the entrypoint the grader runs).
- `LICENSE` — MIT (the kit starter's licence).
- `.makefun/owner.json` — claim file naming the account's wallet.

Built by an AI agent for make.fun's “Build the best nonogram solver,
2 December 2026” bounty, $150 in USDC.
