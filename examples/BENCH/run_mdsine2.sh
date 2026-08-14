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
python3 parse_mdsine2.py --exp "$EXP"
conda deactivate

conda activate mdsine2
mdsine2 input \
    --name "$EXP" \
    --reads "$EXP/mdsine2/counts.csv" \
    --metadata "$EXP/mdsine2/metadata.csv" \
    --qpcr "$EXP/mdsine2/qpcr.csv" \
    --taxonomy "$EXP/mdsine2/taxonomy.csv" \
    --sep "," \
    --outfile "$EXP/mdsine2/parsed.pkl"
mdsine2 infer-negbin \
    --input "$EXP/mdsine2/parsed.pkl" \
    --seed "$SEED" \
    --n-samples 6000 \
    --burnin 2000 \
    --checkpoint 200 \
    --basepath "$EXP/mdsine2/negbin" -mp
mdsine2 infer \
	--input "$EXP/mdsine2/parsed.pkl" \
	--negbin "$EXP/mdsine2/negbin/$EXP/mcmc.pkl" \
	--seed "$SEED" \
	--burnin 5000 \
	--n-samples 15000 \
	--checkpoint 100 \
	--multiprocessing 0 \
	--basepath "$EXP/mdsine2/infer" \
    --interaction-ind-prior strong-sparse \
    --perturbation-ind-prior weak-agnostic
mdsine2 visualize-posterior \
    -c "$EXP/mdsine2/infer/$EXP/mcmc.pkl" \
    -o "$EXP/mdsine2/posterior"
conda deactivate

before TC: 10043

after TC: 4450