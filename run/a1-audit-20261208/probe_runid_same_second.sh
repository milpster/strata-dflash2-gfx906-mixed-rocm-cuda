#!/usr/bin/env bash
# Prove the runner's RUN_ID mint is per-process: two invocations in the same second.
mint() { local RUN_ID; RUN_ID=${RUN_ID-$(date +%Y%m%dT%H%M%S)-$$}; echo "$RUN_ID pid=$$"; }
mint
