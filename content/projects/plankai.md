+++
title = "plank.genous.si"
description = "An evolution simulation running in the browser: animals on a torus with a handwritten feed-forward brain, bred by a genetic algorithm, with live plots of the population's dynamics and weight space. Rust, Dioxus, and wgpu, refreshed from my 2022 PlankAI project."
weight = 0
date = "2026-12-02"
[taxonomies]
tags = ["rust", "dioxus", "wasm", "wgpu", "genetic-algorithms", "cloudflare", "projects"]
[extra]
local_image = "images/plankai.png"
+++

[plank.genous.si](https://plank.genous.si) is a refresh of
[PlankAI](https://github.com/MarioDanielPanuco/plankai), a neural-network and
genetic-algorithm simulation from 2022. The original repository
is kept as it was; the refresh replaces its JavaScript frontend with a Rust
one and is developed with AI assistance.

## What it is

Animals on the unit torus eat food. Each has an eye (a fan of cells that
respond to nearby food) and a small feed-forward brain that turns what the eye
sees into a change of speed and heading. After every generation (2500 steps by
default) a genetic algorithm breeds the next population from the animals that
ate the most. All randomness comes from one seeded generator, so a seed and a
config replay a run exactly, in the browser and headless.

## Features

- **Selection.** Roulette wheel (default), tournament, rank, and Boltzmann.
- **Senses.** An optional second eye for other animals: their proximity, and
  their heading relative to the viewer.
- **Brain input.** One input per eye cell (default), or 8 cosine or
  Haar-wavelet coefficients of the view, which makes the genome independent of
  the number of eye cells.
- **World.** Food scattered uniformly or clustered around moving patches; an
  optional energy budget; an optional second population of predators with its
  own brains and genetic algorithm.
- **Dynamics panels.** Per step: polarization of headings, mean speed,
  nearest-neighbour distance, and a phase portrait of the last 2400 steps. Per
  generation: foods eaten, and the population in weight space (principal-axis
  scatter, path of the mean, singular-value spectrum, effective dimensions).
  Every plot states its definition.
- **Terminal.** A text terminal beside the viewport pauses, fast-forwards
  generations, and restarts with overrides for any config field; every reset
  prints its seed.

Every feature beyond the original behaviour is off by default.

## Stack

- **Cargo workspace.** The core crates (`neural-network`,
  `genetic-algorithm`, `simulation`) come from the original repository,
  extended. The web frontend is a Dioxus 0.7 UI around a wgpu viewport
  (WebGPU, falling back to WebGL2).
- **Headless CLI.** The `plankai` binary runs parameter sweeps over configs
  and seeds to CSV, and transfers an evolved population to another eye
  resolution.
- **Static assets on a Cloudflare Worker.**
