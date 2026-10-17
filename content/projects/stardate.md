+++
title = "STARDATE"
description = "An LCARS-style shipboard science console where every screen is a real physics simulation: stable fluids, 2-D Schrödinger, a free-boundary Grad-Shafranov tokamak equilibrium, Poincaré sections of a kicked twist map, and relativistic timekeeping. Rust, Dioxus, and wgpu/WGSL, running entirely in the browser."
weight = 1
date = "2026-10-16"
[taxonomies]
tags = ["rust", "dioxus", "wasm", "wgpu", "numerics", "cloudflare", "projects"]
[extra]
local_image = "images/stardate.png"
+++

[stardate.hopf.si](https://stardate.hopf.si) is a Star Trek LCARS-styled
science console. The conceit is a starship's instrument panel; the content is
real numerics. Each module states its governing equations on the panel, with
sources, and the visualization is the solver's output, not an animation of it.

## Modules

- **Fluid Deck.** 2-D incompressible Euler on a 256² periodic lattice via a
  stable-fluids scheme (semi-Lagrangian advection, Jacobi pressure projection)
  with vorticity confinement. Five WGSL passes transcribed term-for-term from
  a CPU reference solver. Drag to stir dye, velocity, vorticity, or pressure.
- **Wavefunction Deck.** Time-dependent Schrödinger equation
  (ħ = m = 1) on a 256² lattice, split into coupled real and imaginary fields,
  with phase rendered as hue. Presets: free packet, harmonic trap, barrier
  tunneling, double aperture.
- **Toroidal Confinement Array.** A free-boundary Grad-Shafranov equilibrium
  driven by seven poloidal-field coils. Elongation, triangularity, magnetic-axis
  position, and limited/diverted classification are computed from the coil
  currents on every control change. Tracer dye advects along the poloidal
  field between re-solves, so the flux surfaces paint themselves.
- **Separatrix Cartograph.** Poincaré sections of a kicked twist map for
  tokamak field lines, iterated on the CPU and accumulated into a puncture
  density texture.
- **Temporal Reference.** The namesake: a clock rack (UTC, TAI, TT, and a
  "stardate" defined as decimal days since J2000.0 in Terrestrial Time), the
  GPS relativistic clock-rate budget, and one-way light times to nearby stars.

## Stack

- **Cargo workspace, one-way dependency arrow.** `stardate-engine` is a
  wgpu/WGSL render and GPGPU engine with no Dioxus dependency.
  `stardate-modules` holds a module trait, a static registry, and the
  implementations. `stardate-app` is the Dioxus 0.7 shell that hosts a module
  on a canvas. `stardate-solver` is the frame-chunk codec and control
  vocabulary for an external solver feed.
- **Compile-time KaTeX.** A proc-macro crate renders each dossier's TeX to
  HTML at macro-expansion time with pure-Rust `katex-rs`, so no math renderer
  ships in the WASM bundle and bad TeX is a compile error.
- **GPU-vs-CPU readback gates.** Each GPU solver is tested against its CPU
  reference twin on native wgpu (lavapipe) in CI; a Deno + Chromium CDP harness
  smoke-tests the real browser.
- **Static client-only SPA on Cloudflare Workers.** WebGL2 backend in the
  browser; pushes to `main` validate, tags publish.

## Footprint

Release build, gzip sizes measured on the deployed assets:

| Asset                            | Size                        |
| -------------------------------- | --------------------------- |
| WASM (engine, all solvers, UI)   | 3.10 MB raw, 1.15 MB gzipped |
| JS glue                          | 26 KB gzipped               |
| CSS                              | 1.9 KB gzipped              |

Source is private for now. Email me if you want to see the solver code or the
readback-gate setup.
