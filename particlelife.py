"""
ParticleLife
============
An artificial life simulation. There is no scripted behavior anywhere in
this file — no creature logic, no steering AI, no predator/prey code. Every
particle obeys exactly one rule: a simple attraction/repulsion force toward
particles of each color, defined by a small random matrix. That's it.

And yet, run it, and you get: cells that hold together and drift, swarms
that chase other swarms, orbiting satellites, membranes, predator/prey-like
pursuit, self-replicating-looking blobs — none of it programmed, all of it
*emergent* from a handful of numbers. This is the same class of simulation
(sometimes called "Particle Life" or "Clusters") that convinces people
they're looking at synthetic biology instead of a force equation.

The physics, in full:
  For every pair of particles (species a, species b) within interaction
  range, the force is:
    - strongly repulsive at very short range (particles never collapse
      into a point)
    - attractive or repulsive at medium range, by an amount and SIGN drawn
      from a random matrix M[a][b] — and crucially M[a][b] != M[b][a], so
      "a chases b" and "b flees a" can both be true at once
    - zero beyond a cutoff radius

Everything is vectorized with numpy — the full pairwise force between every
particle and every other particle is computed each frame as matrix
operations, not nested Python loops.

Usage:
    python particlelife.py --particles 1000 --species 6 --frames 300 --out life
    python particlelife.py --preset cells   --out cells
    python particlelife.py --preset chase   --out chase
"""

import argparse
import math

import numpy as np
from PIL import Image, ImageDraw

rng = np.random.default_rng()


# ---------------------------------------------------------------------------
# Species colors
# ---------------------------------------------------------------------------
def hex_to_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i+2], 16) for i in (0, 2, 4)], dtype=float)

SPECIES_COLORS = [
    "#FF5E7E", "#7EF9FF", "#FFE27E", "#A78BFA", "#7EFFA0", "#FF9E5E", "#FF7EF9", "#5EC8FF",
]


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
class ParticleLife:
    def __init__(self, n_particles=1000, n_species=6, box=1.0, r_max=0.10, seed=None,
                 matrix=None):
        self.n = n_particles
        self.k = n_species
        self.box = box
        self.r_max = r_max
        self.beta = 0.28  # inner repulsion-zone fraction of r_max
        self.friction = 0.88
        self.force_scale = 1.0

        if seed is not None:
            global rng
            rng = np.random.default_rng(seed)

        self.pos = rng.uniform(0, box, (self.n, 2))
        self.vel = np.zeros((self.n, 2))
        self.species = rng.integers(0, self.k, self.n)
        self.matrix = matrix if matrix is not None else rng.uniform(-1, 1, (self.k, self.k))

    def step(self, dt=0.02):
        n = self.n
        x = self.pos
        dx = x[:, 0][:, None] - x[:, 0][None, :]
        dy = x[:, 1][:, None] - x[:, 1][None, :]
        # minimum-image convention: toroidal wraparound world
        dx -= self.box * np.round(dx / self.box)
        dy -= self.box * np.round(dy / self.box)
        r = np.sqrt(dx * dx + dy * dy) + 1e-9
