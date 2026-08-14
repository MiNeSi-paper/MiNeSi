import os
import minesi as mns
import numpy as np
import pandas as pd
from argparse import ArgumentParser

parser = ArgumentParser(description="")
parser.add_argument('--exp', action='store', type=str)
args = parser.parse_args()


exp = mns.load(args.exp)
# Counts
columns = []
for t in range(exp.count_table.shape[0]) :
    for j in range(exp.count_table.shape[2]) :
        columns.append(f's{j}-t{t}')
index = [f'T{i}' for i in range(exp.count_table.shape[1])]
mdsine2_counts = pd.DataFrame(np.zeros((exp.count_table.shape[1], exp.count_table.shape[0]*exp.count_table.shape[2])), index=index, columns=columns)
for t in range(exp.count_table.shape[0]) :
    for j in range(exp.count_table.shape[2]) :
        mdsine2_counts[f's{j}-t{t}'] = exp.count_table[t,:,j]

# Metadata
columns = ['subject', 'time']
index = []
for t in range(exp.count_table.shape[0]) :
    for j in range(exp.count_table.shape[2]) :
        index.append(f's{j}-t{t}')
mdsine2_metadata = pd.DataFrame(np.zeros((exp.count_table.shape[0]*exp.count_table.shape[2], 2)), index=index, columns=columns)
for t in range(exp.count_table.shape[0]) :
    for j in range(exp.count_table.shape[2]) :
        mdsine2_metadata.loc[f's{j}-t{t}', 'subject'] = int(j)
        mdsine2_metadata.loc[f's{j}-t{t}', 'time'] = t
mdsine2_metadata['subject'] = mdsine2_metadata['subject'].astype(int)

# qPCR
columns = ['measurement']
index = []
for t in range(exp.count_table.shape[0]) :
    for j in range(exp.count_table.shape[2]) :
        index.append(f's{j}-t{t}')
mdsine2_qpcr = pd.DataFrame(np.zeros((exp.count_table.shape[0]*exp.count_table.shape[2], 1)), index=index, columns=columns)
for t in range(exp.count_table.shape[0]) :
    for j in range(exp.count_table.shape[2]) :
        mdsine2_qpcr.loc[f's{j}-t{t}', 'measurement'] = exp.N[t, :, j].sum()

# Taxonomy
columns = ['sequence', 'kingdom', 'phylum', 'class', 'order', 'family', 'genus', 'species']
index = [f'T{i}' for i in range(exp.count_table.shape[1])]
mdsine2_taxonomy = pd.DataFrame('', index=index, columns=columns)
for i in range(exp.count_table.shape[1]) :
    mdsine2_taxonomy.loc[f'T{i}', 'sequence'] = ''.join(np.random.choice(list('ACGT'), size=150))
    mdsine2_taxonomy.loc[f'T{i}', 'kingdom'] = f'Bacteria'
    mdsine2_taxonomy.loc[f'T{i}', 'phylum'] = np.random.choice(['P1', 'P2', 'P3',])
    mdsine2_taxonomy.loc[f'T{i}', 'class'] = np.random.choice(['C1', 'C2', 'C3', 'C4', 'C5'])
    mdsine2_taxonomy.loc[f'T{i}', 'order'] = np.random.choice(['O1', 'O2', 'O3', 'O4', 'O5', 'O6', 'O7', 'O8', 'O9'])
    mdsine2_taxonomy.loc[f'T{i}', 'family'] = np.random.choice([f'F{i}' for i in range(1, 15)])
    mdsine2_taxonomy.loc[f'T{i}', 'genus'] = np.random.choice([f'G{i}' for i in range(1, 25)])
    mdsine2_taxonomy.loc[f'T{i}', 'species'] = np.random.choice([f'S{i}' for i in range(1, 101)])

# Save to files
os.makedirs(os.path.join(os.getcwd(), args.exp, 'mdsine2'), exist_ok=True)
mdsine2_counts.to_csv(os.path.join(os.getcwd(), args.exp, 'mdsine2', 'counts.csv'))
mdsine2_metadata.to_csv(os.path.join(os.getcwd(), args.exp, 'mdsine2', 'metadata.csv'))
mdsine2_qpcr.to_csv(os.path.join(os.getcwd(), args.exp, 'mdsine2', 'qpcr.csv'))
mdsine2_taxonomy.to_csv(os.path.join(os.getcwd(), args.exp, 'mdsine2', 'taxonomy.csv'))