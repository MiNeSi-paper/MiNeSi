import os
import pathlib
from importlib import resources

import numpy as np
import pandas as pd

from .. import _resources

def _is_path(s:str) -> bool:
    """
    Check if the given string looks like a path.

    :param s: String to check.
    :type s: str

    :return: True if the string is a valid path, False otherwise.
    :rtype: bool
    """
    path = pathlib.Path(s)
    return any(part != '' for part in path.parts) and ('/' in s or '\\' in s or s.startswith('.') or path.suffix != '')

def _load_preset(preset: str) -> pd.DataFrame :
    """
    Load the initial taxa from a preset file. The preset file is a CSV file containing the
    initial taxa and their corresponding intensity and variability values, and the samples library sizes.

    :param preset: Name of the preset file to load (without the .csv extension).
    :type preset: str

    :return: DataFrame containing the initial taxa, their intensity, and variability and the samples library sizes.
    :rtype: pd.DataFrame
    """
    # Check validity of the preset filename
    if _is_path(preset) :
        if os.path.exists(preset) :
            file_path = preset
        else :
            raise FileNotFoundError(f"Preset file <{preset}> not found. Please provide a valid path or a preset name.")
    else :
        file_path = resources.files(_resources).joinpath(f'{preset}.csv')

    with open(file_path, 'r') as f :
        if not f.readable() :
            raise ValueError(f"Preset file <{file_path}> is not readable. Please check the file path and permissions.")
        else :
            df = pd.read_csv(file_path,
                             index_col=0,
                             dtype={'intensity':np.float64, 'variability':np.float64, 'libsize':np.float64})
    # Check indexes
    idx = df.index.astype('str')
    if not idx.str.contains('OTU').all() :
        #df.reset_index(drop=True, inplace=True)
        df.index = df.index.astype('str')

    return df

def _load_copy_number_db(db_name:str, header:int=0,
                         colname:str='16S gene count', prob:bool=True) -> pd.DataFrame:
    """
    Load the copy number database from the resources.

    :param db_name: Name of the copy number database to load (default is 'rrnDB.tsv').
    :type db_name: str

    :return: DataFrame containing the copy number database.
    :rtype: pd.DataFrame
    """
    file_path = resources.files(_resources).joinpath(f'{db_name}')
    df = pd.read_csv(file_path, sep='\t', header=header, low_memory=False)
    df.dropna(subset=[colname], inplace=True)
    copy_numbers = df[colname].values.astype(np.int64)
    
    if prob :
        hist, bin_edges = np.histogram(copy_numbers, bins=np.arange(np.nanmin(copy_numbers), np.nanmax(copy_numbers)+2, 1), density=True)
        prob = hist / hist.sum()
        return prob, bin_edges
    else :
        return copy_numbers
        