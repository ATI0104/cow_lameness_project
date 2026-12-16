# Puts every code folder of hand_in/ on PYTHONPATH, so scripts that import a module from another folder
# (e.g. 07_explain/lameness_explain.py -> 06_classifiers/dino/lameness_finetune.py) find it.
#   source env.sh
HAND_IN="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$(find "$HAND_IN" -name '*.py' -printf '%h\n' | sort -u | tr '\n' ':')${PYTHONPATH:-}"
