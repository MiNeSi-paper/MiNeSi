#!/bin/bash

usage() {
    echo "Usage: $(basename $0) <minesi experiment path> [options]"
    echo "Options:"
    echo "  -s, --seed <seed>   Set the random seed (default: 42)"
    echo "  -h, --help          Show this help message"
}

SEED=42
while [ $# -gt 0 ]; do
    case "$1" in
        -s|--seed) SEED="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) EXP="$1"; shift ;;
    esac
done

if [[ -z "$EXP" ]]; then
    echo "Error: No required positional argument."
    usage; exit 1
fi
n_samples=$( echo $EXP | grep -oP 's_\K\d+' )
n_times=$( echo $EXP | grep -oP 'T_\K\d+' )

source /opt/miniconda3/etc/profile.d/conda.sh

conda activate minesi
python3 parse_elsa.py --exp "$EXP"
conda deactivate

conda activate elsa
lsa_chkdat \
    "$EXP/eLSA/counts.tsv" "$n_samples" "$n_times"
lsa_compute \
    --minOccur 0 \
    --pvalueMethod perm \
    --precision 1000 \
    --bootNum 200 \
    --repNum "$n_samples" \
    --spotNum "$n_times" \
    --transFunc MAD \
    --fillMethod none \
    --normMethod robustZ \
    "$EXP/eLSA/counts.tsv" "$EXP/eLSA/results.tsv"
awk -v OFS='\t' 'NR==1 || $10 < 0.05 {print $1, $2, $3}' "$EXP/eLSA/results.tsv" > "$EXP/eLSA/edge_list.tsv"
awk '$10 < 0.05' "$EXP/eLSA/results.tsv" > "$EXP/eLSA/segnificant.tsv"
conda deactivate