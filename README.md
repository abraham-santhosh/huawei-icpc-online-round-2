# Huawei ICPC Online Round 2 — Version 4

**Preliminary contest score: 877.588 points.** Version 4 passed all 25 preliminary test cases, improving on version 1's 843.617 points by 33.971 points (4.03%).

[solution_v4.cpp](solution_v4.cpp) is a single-file C++17 solver for an agent-ordering optimization problem. It chooses the order in which to run up to 500 agents. Running an agent later makes it pay for a longer input context, while placing two agents next to each other can earn a quality gain or incur a risk penalty. The order must also respect precedence, position windows, and a token-cost budget.

## Build and run

With GCC on Linux or macOS:

```sh
g++ -std=c++17 -O2 solution_v4.cpp -o solution_v4
./solution_v4 < instance.txt
```

With the Visual Studio x64 Developer Command Prompt on Windows:

```bat
cl /nologo /O2 /EHsc /std:c++17 solution_v4.cpp
solution_v4.exe < instance.txt
```

The program reads one instance from standard input and writes a space-separated permutation of one-based agent IDs.

## Input format

| In order | Contents |
|---|---|
| First line | Agent count, initial context length, token-cost budget |
| Next N rows | Base quality, output length, input price, output price for each agent |
| Next N × N values | Directed adjacency gain matrix |
| Next N × N values | Directed adjacency risk matrix |
| Next integer and pairs | Number of precedence edges, then one-based pairs `a b` requiring agent a before agent b |
| Final N rows | Inclusive earliest and latest positions for each agent, one-based |

### A two-agent example

```text
2 10 100
1 2 1 1
1 3 2 1
0 5
0 0
0 0
0 0
1
1 2
1 2
1 2
```

The output is `1 2`. The precedence edge forces this order. Agent 1 costs `10 × 1 + 2 × 1 = 12` and extends the context to 12. Agent 2 costs `12 × 2 + 3 × 1 = 27`. Total cost is 39 against a budget of 100. The transition from 1 to 2 adds five gain units and zero risk.

## How the search works

1. **Score a complete order.** Accumulate each agent's input and output costs, then add gain and risk for consecutive agents. For positive quality, candidate ranking is equivalent to maximizing `log(base quality + adjacency gain) − cost / budget − 0.002 × adjacency risk` in the input's original units. The implementation stores quality, gain and risk in thousandths.
2. **Construct starting orders.** Precompute precedence reachability and try several ways to build orders within the position windows. For up to nine agents, first attempt a time-limited exhaustive search.
3. **Improve the order.** Explore exchanges, merge sections from different starting orders, and reconnect runs with subset dynamic programming. The solver tracks the best budget-feasible order separately from the cheapest one it has seen.

The main search targets approximately 4.47 seconds. The wall-clock cutoff can change the result across machines despite fixed random seeds. If the search finds no budget-feasible order, it returns the cheapest candidate it found, which can still exceed the budget. Larger instances carry no optimality guarantee.

## Verification

Version 4 was compiled with MSVC in C++17 mode. The example above returned `1 2`. On 20 generated instances with two to seven agents, the solver's objective value matched exhaustive enumeration of all feasible permutations. These local checks cover the small-instance path; they do not establish a contest score or large-instance performance.
