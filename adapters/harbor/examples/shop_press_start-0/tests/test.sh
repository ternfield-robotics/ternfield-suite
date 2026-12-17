#!/bin/bash
# Turns the records of the attempt into Harbor's reward file. The MCP server judged the attempt when it ended and
# wrote reward.json. An attempt the agent left before its end has incomplete.json instead and scores 0; so does one
# with no records at all, where the server never started.

records="${TERNFIELD_RECORDS_DIR:-/logs/ternfield}"
verifier="${HARBOR_VERIFIER_DIR:-/logs/verifier}"

mkdir -p "$verifier"
if [ -f "$records/reward.json" ]; then
  cp -r "$records" "$verifier/ternfield"
  python -c 'import json, sys; print(json.load(open(sys.argv[1]))["reward"])' "$records/reward.json" > "$verifier/reward.txt"
else
  if [ -f "$records/incomplete.json" ]; then
    cp -r "$records" "$verifier/ternfield"
  fi
  echo "no reward.json in $records: the attempt did not end" >&2
  echo 0 > "$verifier/reward.txt"
fi
