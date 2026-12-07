#!/usr/bin/env bash
set -euo pipefail
# The generic smoke script defaults to legacy2048 data. These profiles must
# use the same real4096 examples as formal DME, without padding half the input.
export DATASET_PATH=gs://newproject-1-llm_base_models_us-central1/data/pythia_pile_idxmaps_tfrecord_4096
exec /home/lishengping/run_train_smoke_compiled.sh "$@"
