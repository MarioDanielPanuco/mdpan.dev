#/usr/bin/env bash

# nixpkgs-24.11 ships zola 0.19.2, same version as netlify deploy
nix run github:NixOS/nixpkgs/nixos-24.11#zola -- serve
