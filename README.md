# market-maker

A paper market maker on a live public crypto order-level (L3) feed. Fills are simulated from
exact queue position and every paper dollar is attributed to spread, adverse selection,
inventory, and fees. Paper only: no real orders, ever.

## Plan

- Problem: L2 backtests guess queue position and report one P&L number. Measure where market
  making P&L comes from, and how much common L2 fill approximations move it, on live data.
- Result and measurement: a pre-registered forward test (2 to 4 weeks) with frozen bands for
  each P&L component and for the L3-vs-L2 gap.
- How to run: `uv sync && make check`.

## Limits

To be written with the results.
