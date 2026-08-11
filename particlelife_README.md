# 🦠 ParticleLife — Artificial Life From One Equation

No creature logic. No steering AI. No predator/prey code. Every particle in this simulation obeys exactly one rule: a simple attraction/repulsion force toward each color of particle, defined by a small random matrix. That's the entire program.

And yet — run it, and you get living-looking things: cell-like blobs that hold together and drift, swarms that chase other swarms, tentacled organisms, pursuit and flight, structures that look unmistakably *alive*. None of it is scripted. All of it emerges from a handful of numbers.

## The physics, in full
For every pair of particles within interaction range, the force is:
- **Strongly repulsive** at very short range (particles never collapse into a single point)
- **Attractive or repulsive at medium range**, by an amount *and sign* drawn from a random interaction matrix `M[species_a][species_b]` — critically, `M[a][b] ≠ M[b][a]`, so species A can be attracted to B while B is repelled by A at the very same time. This asymmetry is what produces chasing behavior.
- **Zero** beyond a cutoff radius

The entire pairwise force between every particle and every other particle is computed each frame as pure numpy matrix operations — no nested Python loops, no per-particle logic.

## Run it

```bash
pip install numpy pillow

python particlelife.py --particles 900 --species 6 --frames 150 --preset chase --out particle_life
```

Presets:
- `cells` — mostly self-attraction, produces tight blob "organisms"
- `chase` — each species chases the next and flees the previous, producing pursuit/tentacle behavior
- `random` — a fully random interaction matrix; sometimes chaos, sometimes something beautiful

Every `--seed` gives a completely different "species" of emergent life.

## Why it's cool
This is the same phenomenon that makes people ask "wait, is that a simulation of real cells?" — and the honest answer is no, it's eight numbers in a matrix and Newton's second law. The line between "obviously mechanical" and "unmistakably alive" turns out to be thinner than it looks.
