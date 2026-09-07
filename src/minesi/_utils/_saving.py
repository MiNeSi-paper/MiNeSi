import os
import re
import json
import numpy as np
import sparse as sp

from typing import TYPE_CHECKING
from ._custom import ObservableArray

if TYPE_CHECKING :
    from minesi.core import Experiment

class EnhancedJSONEncoder(json.JSONEncoder) :
    def default(self, obj:'Experiment') : 
        if isinstance(obj, (np.ndarray, ObservableArray)) :
            return list(obj)
        if isinstance(obj, list) :
            return [self.default(v) if not self._is_json_serializable(v) else v for v in obj]
        if isinstance(obj, tuple) :
            return list(obj)
        # Handle other numpy types
        if isinstance(obj, (np.integer, np.floating)) :
            return obj.item()
        if isinstance(obj, np.bool_) :
            return bool(obj)
        # Handle the Experiment classes
        if hasattr(obj, '__class__') and obj.__class__.__name__ == 'Experiment' :
            return self._serialize_experiment(obj)
        if hasattr(obj, '__class__') and obj.__class__.__name__ == 'CrossectionalExperiment' :
            return self._serialize_experiment(obj)
        if hasattr(obj, '__class__') and obj.__class__.__name__ == 'LongitudinalExperiment' :
            return self._serialize_long_experiment(obj)
        
        return super().default(obj)
    
    def _is_json_serializable(self, obj) :
        return isinstance(obj, (str, int, float, bool, type(None)))

    def _serialize_experiment(self, obj) :
        return {
            'seed' : obj._seed,
            'state' : obj._state,
            'format' : getattr(obj, 'format', None) ,
            'num_samples' : obj.num_samples,
            'num_taxa' : getattr(obj, 'num_taxa', None),
            'preset' : getattr(obj, 'preset', None),
            'model' : getattr(obj, 'model', None),
            'taxa_names' : getattr(obj, 'taxa_names', None),
            'resources_names' : getattr(obj, 'resources_names', None),
            'map_samples_to_groups' : getattr(obj, 'map_samples_to_groups', None),
            'T' : getattr(obj, 'T', None),
            't' : getattr(obj, 't', None)
        }
    
    def _serialize_long_experiment(self, obj) :
        getattr(obj, 'perturbe_taxa_mask', None)
        return {
            **self._serialize_experiment(obj),
            'perturbe_taxa_mask' : getattr(obj, 'perturbe_taxa_mask', None),
            'perturbe_resources_mask' : getattr(obj, 'perturbe_resources_mask', None),
            'perturbe_resources_params' : getattr(obj, 'perturbe_resources_params', None),
            'perturbe_taxa_params' : getattr(obj, 'perturbe_taxa_params', None)
        }

def _write_pretty(match) :
        text = match.group(0)
        try :
            parsed = json.loads(text)
            if isinstance(parsed, list) and all(isinstance(x, (int, float)) for x in parsed) :
                return json.dumps(parsed)
        except json.JSONDecodeError :
            pass
        return text

def _save_experiment(experiment:'Experiment', path:str, compress:bool) :
    """
    Save the experiment to a folder.
    
    :param experiment: The experiment to save.
    :type experiment: Experiment
    :param path: The path of the folder where to save the experiment.
    :type path: str
    """
    # Save hash
    os.makedirs(path, exist_ok=True)
    hash = experiment.md5sum()
    with open(f'{path}/hash.md5', 'w') as f :
        f.write(hash)

    # Save metadata
    ## Save metadata to json
    os.makedirs(os.path.join(path, 'metadata'), exist_ok=True)
    raw = json.dumps(experiment, indent=4, cls=EnhancedJSONEncoder, ensure_ascii=False)
    pretty = re.sub(r'\[\s*(?:-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?\s*,\s*)*-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?\s*\]', _write_pretty, raw)
    with open(f'{path}/metadata/metadata.json', 'w') as f :
        f.write(pretty)

    ## Save current state
    if hasattr(experiment, 'y_current') and experiment.y_current is not None :
        if compress :
            np.savez_compressed(f'{path}/metadata/state.npz', y_current=experiment.y_current)
        else :
            np.savez(f'{path}/metadata/state.npz', y_current=experiment.y_current)

    ## Save random generator state
    with open(os.path.join(path, 'metadata', 'rng_state.json'), 'w') as f :
        json.dump(experiment._numpy_rng.bit_generator.state, f, indent=4, cls=EnhancedJSONEncoder, ensure_ascii=False)

    ## Save perturbations (if present)
    if hasattr(experiment, 'resource_pert') and experiment.resource_pert is not None :
        perts = {}
        for i, res_pert in enumerate(experiment.resource_pert) :
            if res_pert is None :
                perts[f'res_{i}'] = np.array([], dtype=float)
            else :
                perts[f'res_{i}'] = res_pert
        for i, tax_pert in enumerate(experiment.taxa_pert) :
            if tax_pert is None :
                perts[f'taxa_{i}'] = np.array([], dtype=float)
            else :
                perts[f'taxa_{i}'] = tax_pert
        if compress :
            np.savez_compressed(f'{path}/metadata/perts.npz', resource_pert=experiment.resource_pert)
        else :
            np.savez(f'{path}/metadata/perts.npz', resource_pert=experiment.resource_pert)        

    # Save results arrays to npz
    to_save = {}
    if hasattr(experiment, 'adj_U') and experiment.adj_U is not None :
        to_save['adj_U'] = experiment.adj_U
    if hasattr(experiment, 'adj') and experiment.adj is not None :
        to_save['adj'] = experiment.adj
    if hasattr(experiment, 'N') and experiment.N is not None :
        to_save['N'] = experiment.N
    if hasattr(experiment, 'R') and experiment.R is not None :
        to_save['R'] = experiment.R
    if hasattr(experiment, 'N_traj') and experiment.N_traj is not None :
        to_save['N_traj'] = experiment.N_traj
    if hasattr(experiment, 'R_traj') and experiment.R_traj is not None :
        to_save['R_traj'] = experiment.R_traj
    if hasattr(experiment, 'count_table') and experiment.count_table is not None :
        to_save['count_table'] = experiment.count_table
    if hasattr(experiment, 'libsizes') and experiment.libsizes is not None :
        to_save['libsizes'] = experiment.libsizes

    if len(to_save) > 0 :
        if compress :
            np.savez_compressed(f'{path}/results.npz', **to_save)
        else :
            np.savez(f'{path}/results.npz', **to_save)
        
    # Save parameters
    if hasattr(experiment, 'params') and experiment.params is not None :
        os.makedirs(os.path.join(path, 'parameters'), exist_ok=True)
        params_to_json = {}
        params_to_npz = []
        for key, value in experiment.params.items() :
            if isinstance(value, (str, int, float, bool)) :
                params_to_json[key] = value
            elif isinstance(value, np.ndarray) :
                # Check if all the values in the array are the same, if so save the single value instead of the whole array
                if value.ndim == 1 and np.all(value == value[0]) :
                    params_to_json[key] = value[0]
                else :
                    params_to_npz.append(key)
            else :
                params_to_npz.append(key)
        
        # Save simple parameters to json
        raw = json.dumps(params_to_json, indent=4, cls=EnhancedJSONEncoder, ensure_ascii=False)
        pretty = re.sub(r'\[\s*(?:-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?\s*,\s*)*-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?\s*\]', _write_pretty, raw)
        with open(f'{path}/parameters/params.json', 'w') as f :
            f.write(pretty)

        # Save array parameters to npz
        for key in params_to_npz :
            if isinstance(experiment.params[key], np.ndarray) :
                if compress :
                    np.savez_compressed(f'{path}/parameters/{key}.npz', value=experiment.params[key])
                else :
                    np.savez(f'{path}/parameters/{key}.npz', value=experiment.params[key])
            elif isinstance(experiment.params[key], sp.SparseArray) :
                sp.save_npz(f'{path}/parameters/{key}.npz', experiment.params[key], compressed=compress)
    
    # Save matrices (if present)
    if hasattr(experiment, 'matrices') and experiment.matrices is not None :
        os.makedirs(os.path.join(path, 'matrices'), exist_ok=True)
        for key, value in experiment.matrices.items() :
            if isinstance(value, np.ndarray) :
                if compress :
                    np.savez_compressed(f'{path}/matrices/{key}.npz', value=value)
                else :
                    np.savez(f'{path}/matrices/{key}.npz', value=value)
            elif isinstance(value, sp.SparseArray) :
                sp.save_npz(f'{path}/matrices/{key}.npz', value, compressed=compress)

    # Save captured calls
    if hasattr(experiment, '_captured_calls') :
        with open(f'{path}/manifest.txt', 'w') as f :
            for fun, args in experiment._captured_calls.items() :
                f.write(f'{fun} : {args}\n')

def _make_hashable(obj) :
    """Recursively normalize dicts to be order-independent before hashing."""
    if isinstance(obj, dict) :
        return {k: _make_hashable(v) for k, v in sorted(obj.items(), key=lambda x: str(x[0]))}
    elif isinstance(obj, ObservableArray) :
        return obj._array.astype('U30')
    elif isinstance(obj, sp.SparseArray) :
        if not isinstance(obj, sp.COO) :
            obj = obj.tocoo()
        return {
            'shape': np.ascontiguousarray(obj.shape).copy(),
            'coords': np.ascontiguousarray(obj.coords).copy(),
            'data': np.ascontiguousarray(obj.data).copy()}
    elif hasattr(obj, '__array__'):
        return np.ascontiguousarray(obj).copy()
    
    return obj