import os
import minesi as mns
import numpy as np
import pandas as pd
from argparse import ArgumentParser

parser = ArgumentParser(description="")
parser.add_argument('--exp', action='store', type=str)
args = parser.parse_args()

exp = mns._load_no_pgr(args.exp)
columns = []
for j in range(exp.count_table.shape[2]) :
    for t in range(exp.count_table.shape[0]) :
        columns.append(f's{j}-t{t}')
index = [f'T{i}' for i in range(exp.count_table.shape[1])]
elsa_counts = pd.DataFrame(np.zeros((exp.count_table.shape[1], exp.count_table.shape[0]*exp.count_table.shape[2])), index=index, columns=columns)
for t in range(exp.count_table.shape[0]) :
    for j in range(exp.count_table.shape[2]) :
        elsa_counts[f's{j}-t{t}'] = exp.count_table[t,:,j]

os.makedirs(os.path.join(os.getcwd(), args.exp, 'eLSA'), exist_ok=True)
elsa_counts.to_csv(os.path.join(os.getcwd(), args.exp, 'eLSA', 'counts.tsv'), index_label='#header', sep="\t")