#!/bin/bash
# Serve Mistral 5 Nano on an R9700 + Strix Halo iGPU with the aux split (docs/AUX-DEVICE.md).
#
#   RADIANCE   the installed prefix (default: ../../install)
#   MODELS     the directory holding the converted container (mounted nowhere: the config's
#              `model:` path is used as is when it exists, else MODELS/<its file name>)
#   CONFIG     the configuration (default: nemochonk-nano-6x400k.yaml beside this script)
#   STATE      a writable directory for the expert placement file (default: ./state)
#
# The rank's card must be HIP device 0 and the iGPU device 1 (HIP_VISIBLE_DEVICES=0,1).
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
RADIANCE="${RADIANCE:-$here/../../install}"
CONFIG="${CONFIG:-$here/nemochonk-nano-6x400k.yaml}"
STATE="${STATE:-$here/state}"
mkdir -p "$STATE"

if [ -n "${MODELS:-}" ]; then
    # Point the config's /models/ paths at MODELS without editing the file.
    tmp="$STATE/config.yaml"
    sed "s#model: /models/#model: ${MODELS%/}/#" "$CONFIG" > "$tmp"
    CONFIG="$tmp"
fi

export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1}"
# Adaptive expert placement: the R9700 keeps the experts the traffic routes to most. The half-life
# is in routed selections; this long one suits several sessions that alternate prefill and decode.
export RADIANCE_AUX_ADAPT="${RADIANCE_AUX_ADAPT:-1}"
export RADIANCE_AUX_ADAPT_HALF="${RADIANCE_AUX_ADAPT_HALF:-3276800}"
# An optional starting placement (tools/aux_perm.py); without the file the checkpoint's order is
# used and the adaptive placement converges from there.
if [ -f "$STATE/aux-perm.txt" ]; then export RADIANCE_AUX_PERM="$STATE/aux-perm.txt"; fi

exec "$RADIANCE/bin/radiance" --config "$CONFIG" "$@"
