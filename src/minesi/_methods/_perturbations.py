import logging
from typing import Optional

import numpy as np
import pandas as pd

from .._utils._loader import _load_preset

def _make_groups(num_groups:int, num_samples:int,
                 logger:Optional[logging.Logger]=None,
                 rng:Optional[np.random.Generator]=None) -> np.ndarray :
    """
    Make groups of samples for the experiment.
    """
    div, mod = divmod(num_samples, num_groups)
    idx_samples = rng.permutation(list(range(num_samples)))
    map_samples_to_groups = {i : [idx_samples[i * div + j].item() for j in range(div)] for i in range(num_groups)}
    if mod > 0 :
        for i in range(mod) :
            map_samples_to_groups[i].append(idx_samples[num_groups * div + i])
    
    return map_samples_to_groups
    
def _make_resources_perturbations(num_resources:int,
                                  select_method:str, select_method_params:dict,
                                  strength_method:str, strength_method_params:dict,
                                  rng:Optional[np.random.Generator]) -> np.ndarray :
    """
    Compute the multiplicative perturbation factors for the resources.
    """
    SELECT_METHODS = ['random']
    match select_method :
        case 'random' :
            assert 'p' in select_method_params.keys(), "<p> Percent of perturbed resources not provided"
            p = float(select_method_params['p'])
            if p <= 0 or p > 1 :
                raise ValueError(f"Percent of perturbed resources <p> must be in the range (0, 1], got {p} instead.")
            num_perturbed = int(num_resources * p)
            idx_pert = rng.choice(np.arange(num_resources), size=num_perturbed, replace=False)
        case _ :
            raise ValueError(f"Select method <{select_method}> not implemented yet! Please choose one from: {SELECT_METHODS}")
    
    pert_factors = np.ones(shape=(num_resources, ), dtype=np.float64)
    STRENGTH_METHODS = ['fixed', 'random', 'zero_inflated']
    match strength_method :
        case 'fixed' :
            assert 'f' in strength_method_params.keys(), "<f> Factor of perturbation not provided, \n" \
                                                    "please provide a value for <f> \n" \
                                                    r"i.e., init_perturbed_community(..., strength_method_params= \{'f':<float>, ...\}, ...)"
            f = float(strength_method_params['f'])
            if f <= 0 :
                raise ValueError(f"Factor of perturbation <f> must be greater than 0, got {f} instead.")
            pert_factors[idx_pert] = rng.choice((1/f, f), size=num_perturbed)
        case 'random' :
            assert "range" in strength_method_params.keys(), "<range> Range of perturbatio not provided, \n" \
                                                        "please provide a value for <range> \n" \
                                                        r"i.e., init_perturbed_community(..., strength_method_params=\{'range':<tuple(a,b)>,...\},...)"
            a = int(strength_method_params['range'][0])
            b = int(strength_method_params['range'][1])
            if a <= 0 or b <= 0 or a > b :
                raise ValueError(f"Range of perturbation <range> must be a tuple (a, b) with a > 0, b > 0 and a <= b, got {strength_method_params['range']} instead.")
            pert_factors[idx_pert] = np.where(rng.random(num_perturbed) < 0.5, 1.0/(arr := rng.integers(a, b+1, size=num_perturbed).astype(float)), arr)
        case 'zero_inflated' :
            assert 'x' in strength_method_params.keys(), "<x> Right extreme of perturbation range [0, x] not provided, \n" \
                                                      "please provide a value for <x> \n" \
                                                      r"i.e., init_perturbed_community(..., strength_method_params=\{'x':<int>,...\},...)"
            assert 'percent_zero' in strength_method_params.keys(), "<percent_zero> Percentage of resource to be set to zero not provided, \n" \
                                                                    "please provide a value for <percent_zero> \n" \
                                                                    r"i.e., init_perturbed_community(..., strength_method_params=\{'percent_zero':<float>,...\},...)"
            zero_fraction = float(strength_method_params["percent_zero"])
            range_pert = list(range(int(strength_method_params["x"]) + 1))
            pert_factors[idx_pert] = rng.choice(range_pert, size=len(idx_pert), p = [zero_fraction] + [(1 - zero_fraction) / (len(range_pert) - 1)] * (len(range_pert) - 1)).astype(np.float64)
            # We need to have at least one resource different form zero (or all the species will die)
            if np.sum(pert_factors) == 0 :
                pert_factors[rng.choice(range(len(pert_factors)))] = rng.choice(range_pert[1:len(range_pert)]).astype(np.float64)
            for i in idx_pert :
                if pert_factors[i] != 0 :
                    pert_factors[i] = rng.choice([1 / pert_factors[i], pert_factors[i]])
        case _ :
            raise ValueError(f"Strength method <{strength_method}> not implemented! Please choose one from: {STRENGTH_METHODS}")

    return pert_factors

def _make_taxa_perturbations(num_taxa:int,
                             select_method: str, select_method_params: dict,
                             strength_method: str, strength_method_params: dict,
                             rng:Optional[np.random.Generator]) -> np.ndarray :
    """
    Perturb the community by applying a perturbation to the taxa abundances.
    """
    SELECT_METHODS = ['random']
    match select_method :
        case 'random' :
            assert 'p' in select_method_params.keys(), "<p> Percent of perturbed taxa not provided"
            p = float(select_method_params['p'])
            if p <= 0 or p > 1 :
                raise ValueError(f"Percent of perturbed taxa <f> must be in the range (0, 1], got {p} instead.")
            num_perturbed = int(num_taxa * p)
            idx_pert = rng.choice(np.arange(num_taxa), size=num_perturbed, replace=False)
        case _ :
            raise ValueError(f"Select method <{select_method}> not implemented yet! Please choose one from: {SELECT_METHODS}")
    
    pert_factors = np.zeros(shape=(num_taxa, ), dtype=np.int64)
    STRENGTH_METHODS = ['from_preset', 'fixed', 'random']
    match strength_method :
        case 'from_preset' :
            assert 'preset' in strength_method_params.keys(), "<preset> Preset from which to extract perturbations not provided, \n" \
                                                    "please provide a value for <preset> \n" \
                                                    r"i.e., init_perturbed_community(..., strength_method_params= \{'preset':<str>, ...\}, ...)"
            preset = str(strength_method_params['preset'])
            df = _load_preset(preset)
            intensity = df['intensity'][~np.isnan(df['variability'])].values.astype(np.int64)
            pert_factors[idx_pert] = rng.choice(intensity, size=len(idx_pert), replace=True)
        case 'fixed' :
            assert "x" in strength_method_params.keys(), "<x> Value of perturbation not provided, \n" \
                                                    "please provide a value for <x> \n" \
                                                    r"i.e., init_perturbed_community(..., strength_method_params= \{'x':<int>, ...\}, ...)"
            x = int(strength_method_params['x'])
            if x <= 0 :
                raise ValueError(f"Value of perturbation <x> must be greater than 0, got {x} instead.")
            pert_factors[idx_pert] = x
        case 'random' :
            assert "range" in strength_method_params.keys(), "<range> Range of perturbation not provided, \n" \
                                                        "please provide a value for <range> \n" \
                                                        r"i.e., init_perturbed_community(..., strength_method_params=\{'range':<tuple(a,b)>,...\},...)"
            a = int(strength_method_params['range'][0])
            b = int(strength_method_params['range'][1])
            if a <= 0 or b <= 0 or a > b :
                raise ValueError(f"Range of perturbation <range> must be a tuple (a, b) with a > 0, b > 0 and a <= b, got {strength_method_params['range']} instead.")
            pert_factors[idx_pert] = rng.integers(a, b+1, size=len(idx_pert))
        case _ :
            raise ValueError(f"Strength method <{strength_method}> not implemented! Please choose one from: {STRENGTH_METHODS}")
    
    return pert_factors