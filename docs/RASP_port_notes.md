# RASP: from MATLAB to Python

Source: Rain.m and "Rainwater Analysis and Simulation Program (RASP).m",
github.com/RainwaterHarvesting/Rainwater-Analysis-and-Simulation-Program,
commit 2ae3e00 (2 June 2017). The two files are not redistributed here; to
regenerate the reference outputs, download them from that repository into
tests/matlab_original/ and run tests/make_reference.py (needs GNU Octave). The
regression tests use the stored outputs in tests/reference/ and do not need them.

## Verification

* The original Rain.m was run in GNU Octave for 282 cases: three synthetic
  4-year hourly rainfall records (humid, semiarid and convective regimes) ×
  tank volume (1, 5, 10, 20, 40 m3) × roof area (100, 1000 m2) × irrigated area
  (0, 500, 1000 m2) × indoor population (0, 20, 80), plus 12 cases with
  dewatering enabled. The outputs are stored in tests/reference/.
* rasp/legacy.py (line-by-line translation) reproduces all 20 outputs of every
  case. The largest relative difference is 2.3 × 10^-12 (floating-point
  rounding).
* rasp/model.py (RASP v2, rule "rasp"), given the legacy demand and record
  length, reproduces the original yield, spill, inflow and demand totals to
  within 2 × 10^-12 m3 in all 213 of the 270 non-dewatering cases in which the
  original program conserves mass. In the other 57 cases, defect D2 is active.
* RASP v2 closes the water balance to within 2.2 × 10^-11 m3 in every case,
  for all three operating rules.

## Defects in the original code and corrections

| ID | Defect in Rain.m | Effect | RASP v2 |
| --- | --- | --- | --- |
| D1 | Indoor demand per hour is the daily volume divided by (NPEnd − NPBegin) = 10, but it is applied in hours NPBegin..NPEnd inclusive (11 hours) | Indoor demand 10 % higher than the stated 22.7 L person⁻¹ d⁻¹ | Daily volume spread over exactly the listed hours (08:00–18:00) |
| D2 | When the tank overflows, Outflow is set to the full demand without checking the reserve; storage is then reset to the reserve | Yield exceeds the water available whenever the overflow hour coincides with a demand larger than V(1 − reserve) (for example the 1-hour irrigation pulse in a small tank); mass is not conserved in 57 of 270 test cases | Yield always limited to storage above the reserve |
| D3 | The last (DWTime/24 + 1) days are not simulated, but time-based metrics divide by the full record | Small bias in Pi3t and Pi4t | All supplied steps simulated and counted |
| D4 | Overflow from the inflow of hour t is booked in hour t + 1 | Totals unchanged; event timing shifted by one hour | Overflow booked in the hour of the inflow |
| D5 | The dewatering branch (Dewater < 1) writes future InSpill values that later hours overwrite | Branch not used in 2018 (Dewater = 1) | Not carried over; a controlled-release option can be added if needed |

A latent issue remains in the hour-24 logic, but it is never active with the 2018
demand schedule. Rain.m evaluates hour 24 inside the hour loop 23 times, and the
last evaluation can use a storage value that is overwritten afterwards when hour
23 has a deficit. Hour 23 has no demand in the 2018 schedule. The translation
reproduces this behaviour exactly; RASP v2 does not contain it.

## Size of the corrections (synthetic records only)

Across the 270 non-dewatering cases, correcting D1–D4 changed λWS by a median of
+0.003 (range −0.006 to +0.062) and λRC by a median of −0.001 (range −0.051 to
+0.003). The largest changes occur for small tanks with large irrigation demand
(D2) and for indoor-only systems (D1). The two system configurations reported in
Alamdari et al. (2018) changed as follows:

| Record | Configuration | λWS original → v2 | λRC original → v2 |
| --- | --- | --- | --- |
| Humid | 10 m3, Pop 0 | 0.417 → 0.413 | 0.252 → 0.252 |
| Humid | 20 m3, Pop 80 | 0.548 → 0.557 | 0.700 → 0.679 |
| Semiarid | 10 m3, Pop 0 | 0.119 → 0.119 | 0.420 → 0.407 |
| Semiarid | 20 m3, Pop 80 | 0.131 → 0.137 | 0.945 → 0.935 |
| Convective | 10 m3, Pop 0 | 0.318 → 0.317 | 0.234 → 0.234 |
| Convective | 20 m3, Pop 80 | 0.443 → 0.454 | 0.682 → 0.665 |

These are synthetic records, so the values verify the code. They say nothing
about the 17 cities of the 2018 paper, whose input data are no longer available.
Changes of this size are smaller than most of the projected climate-change signals
reported in 2018 (−17.9 % to +22 % for λWS). They should still be stated in the
new manuscript's Methods, because the new study uses v2 throughout.

## Operating rule

The 2018 paper describes the algorithm as yield-before-storage. The code actually
draws the hour's yield from the storage at the start of the hour (above the
reserve), then adds the hour's inflow and spills any excess:

Y = min(D, max(S − R, 0)); S′ = S − Y + Q; spill = max(S′ − C, 0); S = min(S′, C).

This is the "rasp" rule in v2. The textbook yield-after-spillage ("yas") and
yield-before-spillage ("ybs") rules of Fewkes and Butler (2000) are also
available, so the effect of the rule can be quantified at daily time steps, where
it matters most.
