#!/bin/bash
# Extract 3DMatch, 3DLoMatch and ModelNet40 to ./data (about 940 MB compressed).
set -e
BASE=https://share.phys.ethz.ch/~gseg/Predator

wget --no-check-certificate --show-progress -c $BASE/data.zip
unzip -q -o data.zip
rm data.zip

# See the README for spconv weights. The original Predator weights require MinkowskiEngine.
