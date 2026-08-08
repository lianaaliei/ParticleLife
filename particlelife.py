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
