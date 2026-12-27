#!/bin/bash
# strata-serve.sh — exec the active Control bundle: <control>/<active>/bin/strata serve "$@"
set -euo pipefail
C="$HOME/.local/share/strata/components/control"
V="$(/usr/bin/python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("folder") or d["version"])' "$C/active.json")"
exec "$C/$V/bin/strata" serve "$@"
