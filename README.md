# Interactive 2D Wind Tunnel – Lattice Boltzmann Method (D2Q9)

A live 2D flow simulation in a channel using the **Lattice Boltzmann Method**. Obstacles can be
drawn and erased with the mouse while the simulation is running; the flow reacts in real time.

![Kármán vortex street](media/vortex_street.gif)

*Vorticity behind a cylinder (Re ≈ 100): a Kármán vortex street forms.*

![Velocity magnitude](media/speed.png)

*Velocity magnitude for the same flow.*

## Method

The fluid is described by particle distribution functions fᵢ on a **D2Q9** lattice (9 discrete
velocities). Each time step consists of

1. **Collision** – BGK relaxation towards the local equilibrium,
   fᵢ ← fᵢ − (fᵢ − fᵢᵉᑫ) / τ, with τ = 0.58 (kinematic viscosity ν = (τ − ½)/3),
2. **Streaming** – each fᵢ moves one lattice site along its velocity cᵢ,
3. **Boundary conditions**
   - obstacles and channel walls: bounce-back (no-slip),
   - inlet (left): Zou/He velocity boundary with u = 0.16,
   - outlet (right): zero-gradient outflow.

Density and velocity follow from the moments ρ = Σ fᵢ and ρu = Σ fᵢ cᵢ. The vorticity
ω = ∂ₓu_y − ∂ᵧuₓ is computed with central differences.

Grid: 200 × 100 cells, rendered with Pygame.

## Controls

| Input | Action |
|---|---|
| Left mouse button | draw obstacle |
| Right mouse button | erase obstacle |
| `V` | switch between velocity and vorticity view |
| `C` | clear all obstacles and reset the flow |
| `Space` | pause |
| `Esc` | quit |

Tip: a perfectly symmetric obstacle in the middle of the channel gives a steady, symmetric wake.
Draw it slightly off-centre (or add a small bump) and the vortex street starts.

## Running

```bash
pip install -r requirements.txt
python wind_tunnel.py
```

## Author

Andreas Rössler – MSc Physics student, University of Vienna
