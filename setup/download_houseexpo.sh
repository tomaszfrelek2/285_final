#!/usr/bin/env bash
# Download HouseExpo (MIT license, 35,126 2D floor plans) into data/raw/json.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
if [ ! -d data/raw/HouseExpo ]; then
  git clone --depth 1 https://github.com/TeaganLi/HouseExpo.git data/raw/HouseExpo
fi
tar -xzf data/raw/HouseExpo/HouseExpo/json.tar.gz -C data/raw
echo "HouseExpo floor plans in data/raw/json: $(ls data/raw/json | wc -l)"
