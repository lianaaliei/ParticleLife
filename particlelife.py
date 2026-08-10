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

        within = r < self.r_max
        rn = r / self.r_max  # normalized distance 0..1

        a_mat = self.matrix[self.species[:, None], self.species[None, :]]

        # piecewise force curve: hard repulsion inside beta, attraction/
        # repulsion (sign from matrix) in a triangular bump from beta..1
        f = np.zeros_like(r)
        inner = rn < self.beta
        f_inner = (rn / self.beta - 1.0)
        mid = (~inner) & within
        f_mid = a_mat * (1 - np.abs(2 * rn - 1 - self.beta) / (1 - self.beta))

        f = np.where(inner, f_inner, np.where(mid, f_mid, 0.0))
        np.fill_diagonal(f, 0.0)

        fx = -(f * dx / r).sum(axis=1)
        fy = -(f * dy / r).sum(axis=1)

        self.vel[:, 0] = self.vel[:, 0] * self.friction + fx * self.force_scale * dt
        self.vel[:, 1] = self.vel[:, 1] * self.friction + fy * self.force_scale * dt

        self.pos += self.vel * dt
        self.pos %= self.box


# ---------------------------------------------------------------------------
# Presets — hand-picked interaction matrices known to produce striking
# emergent behavior (cells, chases, orbits)
# ---------------------------------------------------------------------------
def preset_matrix(name, k, seed):
    r = np.random.default_rng(seed)
    if name == "cells":
        m = -0.3 * np.eye(k) + r.uniform(-0.15, 0.55, (k, k))
        np.fill_diagonal(m, r.uniform(0.5, 0.9, k))
        return m
    if name == "chase":
        m = np.zeros((k, k))
        for i in range(k):
            m[i, i] = r.uniform(0.3, 0.6)
            m[i, (i + 1) % k] = r.uniform(0.5, 0.9)     # chases the next species
            m[i, (i - 1) % k] = r.uniform(-0.9, -0.5)   # flees the previous species
        return m
    return r.uniform(-1, 1, (k, k))


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def render_run(sim, n_frames, out_prefix, size=760, fade=0.90, save_every=1,
               warmup=60, glow=True):
    colors = [hex_to_rgb(c) for c in SPECIES_COLORS[:sim.k]]
    canvas = np.zeros((size, size, 3), dtype=np.float32)
    frames = []

    for f in range(warmup):
        sim.step()

    for frame in range(n_frames):
        sim.step()
        canvas *= fade

        px = (sim.pos[:, 0] / sim.box * size).astype(int) % size
        py = (sim.pos[:, 1] / sim.box * size).astype(int) % size

        for s in range(sim.k):
            m = sim.species == s
            if not m.any():
                continue
            canvas[py[m], px[m]] = np.maximum(canvas[py[m], px[m]], colors[s] * 1.0)
            if glow:
                for ddx, ddy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    xx = (px[m] + ddx) % size
                    yy = (py[m] + ddy) % size
                    canvas[yy, xx] = np.maximum(canvas[yy, xx], colors[s] * 0.35)

        if frame % save_every == 0:
            img_arr = np.clip(canvas, 0, 255).astype(np.uint8)
            frames.append(Image.fromarray(img_arr))
        print(f"  frame {frame + 1}/{n_frames}", end="\r")
    print()

    gif_path = f"{out_prefix}.gif"
    png_path = f"{out_prefix}.png"
    frames[-1].save(png_path)
    keep = frames[-90:] if len(frames) > 90 else frames
    keep[0].save(gif_path, save_all=True, append_images=keep[1:], duration=40, loop=0)
    return png_path, gif_path


def main():
    parser = argparse.ArgumentParser(description="ParticleLife — emergent artificial life from simple force rules")
    parser.add_argument("--particles", type=int, default=1000)
    parser.add_argument("--species", type=int, default=6)
    parser.add_argument("--frames", type=int, default=260)
    parser.add_argument("--preset", choices=["random", "cells", "chase"], default="cells")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--size", type=int, default=760)
    parser.add_argument("--out", default="particle_life")
    args = parser.parse_args()

    seed = args.seed if args.seed is not None else int(rng.integers(0, 1_000_000))
    matrix = None if args.preset == "random" else preset_matrix(args.preset, args.species, seed)

    print(f"Simulating {args.particles} particles, {args.species} species, preset='{args.preset}' (seed={seed})")
    sim = ParticleLife(n_particles=args.particles, n_species=args.species, seed=seed, matrix=matrix)

    png, gif = render_run(sim, args.frames, args.out, size=args.size)
    print(f"Saved {png} and {gif}")


if __name__ == "__main__":
    main()
