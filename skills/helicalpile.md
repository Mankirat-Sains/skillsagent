# Helical Pile Review Skill

## Purpose
Verify that each helical pile (P1, P2, etc.) shown on the drawing is adequate for the tributary area it supports by computing applied load and mapping it to the required pile designation using the helical table.

---

## Core Logic

For each pile:

1. Determine tributary area
2. Determine applied load
3. Map load → required pile designation (P1, P2, etc.)
4. Compare required vs drawing pile
5. Return pass/fail + reasoning

---

## Load Basis

### Default (standard deck)
- Dead = 10 psf
- Live = 40 psf
- Total = 50 psf (unfactored)

\[
P = A_t \times 50
\]

### Override rules
Use project notes instead if:
- roof / snow load present
- helical page specifies different loads
- factoring is explicitly required

Priority:
1. project notes
2. helical notes
3. office default

---

## Tributary Area

\[
A_t = W_t \times L_t
\]

### Tributary Width

- One-sided beam:
  \[
  W_t = \frac{joist\ span}{2} + cantilever
  \]

- Two-sided beam:
  \[
  W_t = \frac{left}{2} + \frac{right}{2}
  \]

---

### Tributary Length

- Interior pile:
  \[
  L_t = \frac{L_{left}}{2} + \frac{L_{right}}{2}
  \]

- End pile:
  \[
  L_t = \frac{L}{2} + cantilever
  \]

---

## Applied Load

\[
P = A_t \times q
\]

Default:
\[
P = A_t \times 50
\]

---

## Pile Selection

Use the helical table:

1. Find load range containing \(P\)
2. Get required pile (P1, P2, P3, etc.)
3. Get required torque from same row

---

## Pass / Fail

- PASS → drawing pile ≥ required pile
- FAIL → drawing pile < required pile

---

## Required Output (per pile)

```json
{
  "pile_id": "",
  "tributary_area_sf": 0,
  "load_basis_psf": 50,
  "applied_load_lb": 0,
  "drawing_pile": "",
  "required_pile": "",
  "required_torque": 0,
  "result": "pass | fail",
  "reasoning": ""
}

Rules
Do NOT trust drawing pile labels
Always compute area → load → pile
Do NOT invent torque formulas
Use table lookup for torque
Include cantilevers where applicable
Exclude unsupported areas

Edge Cases
roof / snow load → override 50 psf
corner piles → reduced tributary area
interior piles → often governing
irregular geometry → break into shapes
unclear geometry → return uncertainty

Reasoning Order (MANDATORY)
identify pile location
determine supported beam
compute tributary width
compute tributary length
compute area
compute load
map to pile
compare to drawing