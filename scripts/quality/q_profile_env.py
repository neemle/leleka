#!/usr/bin/env python3
"""The engine_env of a serve profile as shell exports, with the lossy keys left out.

  q_profile_env.py PROFILE

A profile's engine_env is what `leleka up` starts the engine with. The keys of the LOSSY route tail skip are not exported: they change what the model
computes for a reason that has nothing to do with the setting under study, and a caller comparing two settings must be able to say it held them off.
Each one dropped is reported on a `# left off:` line, so the reader of the run log sees what was not applied. Everything else is exported verbatim.
"""
import json
import sys

LOSSY = ("LELEKA_ROUTE_TAIL_SKIP", "LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED")


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    with open(sys.argv[1], encoding="utf-8") as handle:
        engine_env = json.load(handle).get("engine_env", {})
    for key, value in engine_env.items():
        if key in LOSSY:
            print("# left off (lossy): %s=%s" % (key, value))
        else:
            print("export %s=%r" % (key, value))
    return 0


if __name__ == "__main__":
    sys.exit(main())