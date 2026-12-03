# FARCO

FARCO coordinates delivery routes among carriers that share task locations selectively. A receiving carrier uses its current routes and fleet capacity to decide which coarse task records to request. The carriers quote complete replacement routes, and a coordinator selects compatible offers from their summaries.

This repository accompanies *Progressive bounded queries for collaborative delivery routing under limited information sharing*. It provides the Cond location decoder, the FARCO routing algorithm, post-routing leave-one-out (LOO) settlement, and the 240 semi-synthetic Yantai benchmark conditions used in the main study. The commands below cover these three methods and the archived LOO results.

## Run a benchmark instance

Fresh routing and coalition pricing use **64-bit Windows and CPython 3.13**. The implementation tracks four quotation workers and a separate coordinator using Windows process handles. From the repository root, run the following commands in PowerShell.

```powershell
py -3.13 -m venv ..\farco-env
..\farco-env\Scripts\python.exe -m pip install -r requirements.txt
..\farco-env\Scripts\python.exe run.py run --case N5_F01_m50
```

This instance has five carriers with 50 tasks each. The command decodes authorised reports, constructs and verifies routes, prices the coalitions and settles the carrier accounts. A final step measures the fixed routes at the held-out stop locations. Results are written to `runs/N5_F01_m50/`. For a second run, use a fresh directory such as `--output runs/second-run`. Use `--skip-evaluation` to omit the final stop-based measurement.

| Output | Contents |
| --- | --- |
| `routes.json` | Executing carrier, visit order, planning distance and quoted cost for each route |
| `carriers.csv` | Standalone cost, execution cost, share of savings, transfer and final cost for each carrier |
| `settlement.json` | Coalition costs, allocation weights, budget checks and tested exit gains |
| `evaluation.json` | Total distance of the fixed routes at stop locations, in metres |
| `result.json` | Case summary, validity checks and elapsed time by stage |

In the [reference example](examples/N5_F01_m50/summary.json), five routes cover all 250 tasks. The plan costs 965,172.96 distance-equivalent units and saves 288,632.69 relative to independently reoptimised standalone routes. Carrier C04 incurs 416,010.84 in execution cost and receives a transfer of 144,250.36, leaving it with a final cost of 271,760.48. [Visit orders](examples/N5_F01_m50/routes.json) · [Carrier accounts](examples/N5_F01_m50/carriers.csv)

## Method implementation

| Paper component | Where to find it |
| --- | --- |
| Cond location release and decoding | [Report generation and conditional geometric median](farco/cond.py) · [Carrier-specific planning views](farco/authorized_views.py) |
| FARCO route coordination | [Coordination procedure](farco/coordination.py) · [Selection from route summaries](farco/coordinator.py) |
| Progressive bounded queries (BQ) | [Owner region index, insertion lower bound and shortlist stopping rule](farco/bounded_query.py) |
| Complete-route quotation | [Four starting solutions and carrier quotes](farco/route_quotation.py) · [Neighbourhood search](farco/sequence_search.py) |
| Coalition pricing and settlement | [Coalition costs](farco/coalition.py) · [LOO contributions](farco/loo.py) · [Transfers and equal-savings fallback](farco/settlement.py) |

The BQ implementation is in `OwnerIndex` and `Query`. For a fixed route state, candidate set and tie-breaking rule, the receiver can stop once every remaining region has a lower bound above the cost of its eighth-ranked candidate, allowing for the numerical margin. The [route verifier](farco/route_verification.py) checks the resulting shortlist against a full scan.

## Benchmark data

There are 20 parent instances for each carrier count of 5, 10 and 15. Each parent supplies four nested task sets of 50, 100, 200 and 400 tasks per carrier. The 60 parents give 240 conditions and 450,000 task occurrences across the nested sizes. All inputs needed to run these conditions are included. [Data source, construction and attribution](DATA_NOTICE.md)

| Location | Contents |
| --- | --- |
| `instances/index.json` | Case identifiers, parent instances, sizes, topology and checksums |
| `instances/planning/<case>/` | Ownership, depots, owner-local planning positions, coarse positions and conditional reports |
| `instances/evaluation/<parent>.json.gz` | Stop-based evaluation positions keyed by benchmark task token |
| `instances/resources.json` | Recorded processor assignments for routing and settlement |
| `reference/settlement-inputs.json.gz` | Previously certified coalition costs and reference carrier payments |

The benchmark simulates carriers and their coordinator on a trusted host. Carriers use their own planning positions, authorised decoded positions for eligible external tasks, and acquired coarse positions. The released benchmark contains both owner-local planning data and the separate evaluation data. The evaluation process reads stop positions after the routes are fixed.

## Reproduce the settlement results

```powershell
..\farco-env\Scripts\python.exe run.py list
..\farco-env\Scripts\python.exe run.py replay
..\farco-env\Scripts\python.exe run.py replay --case N10_F13_m400
```

`replay` computes transfers from the archived costs. Five-carrier cases have costs for all 30 nonempty proper coalitions. The 10- and 15-carrier cases have costs for standalone carriers and coalitions formed by excluding one carrier. The reference file contains 6,400 such costs. All 240 archived settlements satisfy budget balance, execution-cost coverage and individual rationality. In 50 conditions at least one tested coalition of all but one carrier has an incentive to withdraw. `N10_F13_m400` is the case in which total LOO weight falls within the zero tolerance and nonnegative savings are shared equally.

Fresh route quotes use a wall-time limit of approximately 0.42 seconds per start. Hardware and scheduling can affect a newly selected plan. Routing has a 600-second outer limit and a separate 300-second verification limit. Coalition pricing and certification share a 3,600-second case limit. Completed checkpoints are retained in the run directory.

The Cond lookup table can also be rebuilt from the release model.

```powershell
..\farco-env\Scripts\python.exe cond_quadrature\rebuild_table.py --output runs/cond-table
```

The [source map](SOURCE_MAP.json) records the provenance and checksums of the implementation. Dependency versions are in [requirements.txt](requirements.txt).

