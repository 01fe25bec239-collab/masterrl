#!/usr/bin/env bash
set -euo pipefail

# Hosted runners also carry third-party feeds that can fail independently of Ubuntu.
ubuntu_sources=(-o Dir::Etc::sourcelist=sources.list.d/ubuntu.sources -o Dir::Etc::sourceparts=-)
sudo apt-get "${ubuntu_sources[@]}" update
sudo apt-get "${ubuntu_sources[@]}" install -y "$@"
