#!/bin/bash

RUNNAME="mns-prf-cpu-t_200-s_100-f_dense-c_4"
echo "Running $RUNNAME"
cgmemtime -t bash -c "python3 profiling/profiling-cpu.py -t 200 -s 100 -f dense -c 4 >/dev/null 2>&1" 2>&1 | \
grep -v "Can't remove" | \
sed "s/^/${RUNNAME};/" >> profiling/cpu.log
sleep 5

n_taxa=(200)
n_samples=(100 200)
fmts=("sparse")
n_cores=(1 2 4)

#echo "run;user;sys;wll;child_RSS_high;group_mem_high" > "profiling/cpu.log"
for taxa in "${n_taxa[@]}"; do
    for samples in "${n_samples[@]}"; do
        for fmt in "${fmts[@]}"; do
            for cores in "${n_cores[@]}"; do
                RUNNAME="mns-prf-cpu-t_${taxa}-s_${samples}-f_${fmt}-c_${cores}"
                echo "Running $RUNNAME"
                cgmemtime -t bash -c "python3 profiling/profiling-cpu.py -t $taxa -s $samples -f $fmt -c $cores >/dev/null 2>&1" 2>&1 | \
                grep -v "Can't remove" | \
                sed "s/^/${RUNNAME};/" >> profiling/cpu.log
                sleep 5
            done
        done
    done
done
