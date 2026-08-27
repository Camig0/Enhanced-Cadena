from __future__ import annotations

from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorSampler
from qiskit.visualization import plot_histogram
import matplotlib.pyplot as plt
from qiskit import QuantumRegister, ClassicalRegister
from qiskit.circuit.library import StatePreparation


import sys
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

import qiskit
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector, state_fidelity


import csv
import json
import numpy as np
import pandas as pd
from pathlib import Path


import json
import os
import tempfile
from pathlib import Path
from datetime import date, datetime

import numpy as np

from datetime import datetime


# --- Safety: confirm no path to real quantum hardware exists in this kernel ---

DIGITS = np.arange(1, 10)
N_QUBITS = 4
N_DIM = 16
QUBITS = list(range(N_QUBITS))
SAMPLER = StatevectorSampler()


try:
    import qiskit_algorithms
except ImportError:
    import qiskit_algorithms

from qiskit_algorithms import IterativeAmplitudeEstimation, EstimationProblem



# Same safety guarantee as the setup cell above: qiskit-algorithms only adds a local
# amplitude-estimation *algorithm*, not a hardware backend. Re-confirm no path to real
# quantum hardware has been introduced by this new dependency.
try:
    import qiskit_ibm_runtime  # noqa: F401
    raise RuntimeError("qiskit_ibm_runtime is importable -- refusing to proceed for safety")
except ImportError:
    print("Safety check passed: qiskit_ibm_runtime is still NOT installed.")

# ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#
# Probability Mapping Functions
#
#----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def benford_pmf():
    p = np.log10(1.0 + 1.0 / DIGITS)
    assert np.isclose(p.sum(), 1.0, atol=1e-12)
    return p

def alt_pmf():
    p = np.flip(benford_pmf())
    assert np.isclose(p.sum(), 1.0, atol=1e-12)
    return p

def to_amplitudes(pmf):
    pmf = np.asarray(pmf, dtype=float)
    assert pmf.shape == (9,)
    assert np.all(pmf >= -1e-12)
    amps = np.zeros(N_DIM, dtype=float)
    amps[1:10] = np.sqrt(np.clip(pmf, 0.0, None))
    assert np.isclose(np.linalg.norm(amps), 1.0, atol=1e-9)
    return amps

def probs_from_amplitudes(amps):
    return np.asarray(amps).real[1:10] ** 2

pB, pA = benford_pmf(), alt_pmf()
amp_B_ideal = to_amplitudes(pB)
amp_A_ideal = to_amplitudes(pA)


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#
# STATE MIXING
#
#----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


def mix_states(amp_benford, amp_alt, lam, weight_mode="sqrt"):
    '''Coherent superposition of two IDEAL (exact) normalized amplitude
    vectors -- no sampling noise. lam=1 -> pure Benford (good), lam=0 ->
    pure Uniform (bad).
    weight_mode="sqrt" (PRIMARY): sqrt(lam)*B + sqrt(1-lam)*U
    weight_mode="linear" (comparison, same orientation): lam*B + (1-lam)*U
    Returns (mixed_normalized_amplitudes, premix_norm) -- premix_norm != 1
    reflects interference between non-orthogonal inputs (diagnostic).'''
    assert -1e-12 <= lam <= 1 + 1e-12
    lam = min(max(lam, 0.0), 1.0)
    if weight_mode == "sqrt":
        w_b, w_u = np.sqrt(lam), np.sqrt(1.0 - lam)
    elif weight_mode == "linear":
        w_b, w_u = lam, (1.0 - lam)
    else:
        raise ValueError(weight_mode)
    raw = w_b * amp_benford + w_u * amp_alt
    premix_norm = np.linalg.norm(raw)
    assert premix_norm > 1e-12
    return raw / premix_norm, premix_norm #premix norm peaks at a maximum of 0.5 lambda
 
def mix_probabilities_then_encode(pmf_benford, pmf_alt, lam):
    '''Baseline: mix probabilities (not amplitudes), same orientation (lam=1->Benford).'''
    assert -1e-12 <= lam <= 1 + 1e-12
    lam = min(max(lam, 0.0), 1.0)
    p = lam * pmf_benford + (1.0 - lam) * pmf_alt
    assert np.isclose(p.sum(), 1.0, atol=1e-9)
    return to_amplitudes(p)


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#
# IQAE WRAPPER + Noise
#
#----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator
from qiskit_aer.primitives import SamplerV2
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError
from qiskit.transpiler import Target
from qiskit.circuit import Measure
from qiskit.circuit.library import UnitaryGate
from qiskit import transpile
from qiskit.primitives import BaseSamplerV2


# ------ NOISE ------


def prep_gate(vec, label):
    """4-qubit state-prep as an opaque, invertible, noise-exempt unitary."""
    qc = QuantumCircuit(4)
    qc.append(StatePreparation(vec), range(4))
    return UnitaryGate(Operator(qc).data, label=label)


def noise_at(p2q):
    return make_noise_model(p1q=p2q/10, p2q=p2q, p_readout=3*p2q)


def make_noise_model(p1q, p2q, p_readout):
    nm = NoiseModel()
    if p1q > 0:
        nm.add_all_qubit_quantum_error(
            depolarizing_error(p1q, 1), ['u', 'u1', 'u2', 'u3', 'h', 'x', 'sx', 'rz'])
    if p2q > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(p2q, 2), ['cx', 'cz'])
    if p_readout > 0:
        # only the ancilla is ever measured
        nm.add_readout_error(
            ReadoutError([[1 - p_readout, p_readout], [p_readout, 1 - p_readout]]), [0])
    return nm  # 'unitary' deliberately absent -> state prep stays clean

_KEEP = {'u', 'u1', 'u2', 'u3', 'p', 'rz', 'rx', 'ry', 'sx', 'x', 'y', 'z',
         'h', 's', 'sdg', 't', 'tdg', 'id', 'cx', 'cz', 'swap',
         'measure', 'barrier', 'reset', 'unitary'}


def flatten_for_aer(circ, max_rounds=15):
    """Unroll every instruction Aer can't run, leaving 'unitary' intact.
    Uses decompose(), not transpile() -- BasisTranslator panics when 'unitary'
    is a target basis gate."""
    for _ in range(max_rounds):
        todo = sorted({i.operation.name for i in circ.data} - _KEEP)
        if not todo:
            return circ
        circ = circ.decompose(gates_to_decompose=todo)
    raise RuntimeError(f"could not flatten: {todo}")


class TranspilingSampler(BaseSamplerV2):
    def __init__(self, inner):
        self._inner = inner

    def run(self, pubs, *, shots=None):
        new = []
        for p in pubs:
            circ, rest = (p[0], p[1:]) if isinstance(p, tuple) else (p, ())
            new.append((flatten_for_aer(circ),) + rest)
        return self._inner.run(new, shots=shots)


def make_sampler(noise:tuple[float], seed=None, shots=4096):

    nm = make_noise_model(noise[0], noise[1], noise[2]) if noise[0] > 0 else None      # None, not an empty NoiseModel
    if nm is not None:
        nm.add_basis_gates(['unitary', 'u', 'cx', 'h', 't', 'tdg', 'x', 'p', 'rz'])
    backend_options = {"method": "density_matrix", "seed_simulator": seed}
    if nm is not None:
        backend_options["noise_model"] = nm
    return TranspilingSampler(
        SamplerV2(default_shots=shots, seed=seed,
                  options={"backend_options": backend_options}))




# -------- IQAE WRAPPER ---------


def IAE_SWAP_wrapper(epsilon_target:float, alpha:float, lambda_p:float, sampler=SAMPLER):
    mixed_state, premix_norm = mix_states(amp_B_ideal, amp_A_ideal, lambda_p)

    # Benford Distribution

    ideal_vector = amp_B_ideal[::]

    # Alternative Distribution

    data_vector = mixed_state[::]

    # STATE PREP ---------------------------------------------

    #create registers
    ancilla = QuantumRegister(1,'ancilla') # Auxillary/Ancilla Qubit
    ideal = QuantumRegister(4,'ideal') # Benford
    data = QuantumRegister(4,'data') # Data

    # SWAP TEST CIRCUIT

    state_prep = QuantumCircuit(ancilla, ideal, data)

    state_prep.append(prep_gate(ideal_vector, 'prep_ideal'), ideal)
    state_prep.append(prep_gate(data_vector, 'prep_data'), data)

    state_prep.h(ancilla[0])
    for i in range(4):
        state_prep.cswap(ancilla[0], ideal[i], data[i])
    state_prep.h(ancilla[0])

    objective_qubit = state_prep.find_bit(ancilla[0]).index
    
   

    # ESTIMATION ---------------------------------------------

    problem = EstimationProblem(state_preparation=state_prep, objective_qubits=[objective_qubit])

    iae = IterativeAmplitudeEstimation(epsilon_target=epsilon_target, alpha=alpha, sampler=sampler)
    iae_result = iae.estimate(problem)

    a_hat = iae_result.estimation
    a_ci_lo, a_ci_hi = iae_result.confidence_interval
    oracle_queries = iae_result.num_oracle_queries

    raw_results = {"a_hat": a_hat, "confidence_interval": (a_ci_lo, a_ci_hi) , "oracle_queries": oracle_queries}

    # SUMMARY -------------------------------------------------

    exact_overlap_sq = float(np.vdot(ideal_vector, data_vector).real) ** 2
    exact_p0 = 0.5 + 0.5 * exact_overlap_sq

    # IQAE-derived overlap/fidelity estimate
    iqae_fidelity = 1 - 2 * a_hat
    iqae_fidelity_ci = (1 - 2 * a_ci_hi, 1 - 2 * a_ci_lo) #ci for a or sqrt(P(1))
    comparison = pd.DataFrame({
    "method": ["Exact (ground truth)", "Iterative QAE"],
    "fidelity_estimate": [exact_overlap_sq, iqae_fidelity],
    "abs_error_vs_exact": [0.0, abs(iqae_fidelity - exact_overlap_sq)],
    "circuit_evaluations": [np.nan, oracle_queries],
    })

    return raw_results, comparison



# ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#
# FIDELITY BASIS
#
#----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def fidelity_qiskit(amp_a, amp_b):
    '''Real Qiskit fidelity between two amplitude vectors (local computation).'''
    return float(state_fidelity(Statevector(np.asarray(amp_a).astype(complex)),
                                 Statevector(np.asarray(amp_b).astype(complex))))

def Lambda_to_basis(lambda_p:float):
    '''Returns a number in the fidelity scale'''
    m_sqrt, norm_sqrt = mix_states(amp_B_ideal, amp_A_ideal, lambda_p, "sqrt")
    return fidelity_qiskit(m_sqrt, amp_B_ideal)


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#
# RUN TESTS
#
#----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


def timestamp_str() -> str:
    """Return current time as 'mm-dd-yyyy-hh-mm-ss'."""
    return datetime.now().strftime("%m-%d-%Y-%H-%M-%S")


RESULTS_PATH = "results/"

RAW_PATH = "raw/"


def to_serializable(value):
    """Recursively convert numpy scalars/arrays into plain Python types."""
    if isinstance(value, np.generic):        # np.float64, np.int64, np.bool_, ...
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [to_serializable(v) for v in value]
    if isinstance(value, dict):
        return {k: to_serializable(v) for k, v in value.items()}
    return value


def flatten_dict(d: dict, parent_key: str = "", sep: str = ".") -> dict:
    """Flatten a nested dict into one CSV row.
    Nested dicts    -> dot-separated keys ('ci.lo', 'ci.hi')
    Short lists/tuples/arrays (<=8 elems) -> indexed keys ('ci.0', 'ci.1')
    Long lists/arrays -> JSON string (so a 10,000-element array doesn't
    become 10,000 columns)"""
    items = {}
    for k, v in d.items():
        key = f"{parent_key}{sep}{k}" if parent_key else str(k)
        v = to_serializable(v)
        if isinstance(v, dict):
            items.update(flatten_dict(v, key, sep))
        elif isinstance(v, list):
            if len(v) <= 8:
                items.update(flatten_dict({str(i): x for i, x in enumerate(v)}, key, sep))
            else:
                items[key] = json.dumps(v)
        else:
            items[key] = v
    return items


def append_csv_row(row: dict, path: str, results_path: str = RESULTS_PATH) -> None:
    """Append a (possibly nested / numpy-containing) dict as one CSV row.
    Raises on schema mismatch rather than silently misaligning columns --
    start a new file if the result shape changes."""
    flat_row = flatten_dict(row)
    full_path = Path(results_path) / path
    full_path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = full_path.exists()
    if file_exists:
        with open(full_path, "r", encoding="utf-8") as f:
            existing_header = next(csv.reader(f), [])
        if existing_header and set(existing_header) != set(flat_row.keys()):
            missing = set(existing_header) - set(flat_row.keys())
            extra = set(flat_row.keys()) - set(existing_header)
            raise ValueError(
                f"Schema mismatch appending to {full_path.name}: "
                f"missing={missing or '{}'}, new={extra or '{}'}. "
                f"Start a new file if the result shape changed."
            )

    with open(full_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat_row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(flat_row)


def _jsonable(obj):
    """Recursively coerce numpy / project objects into JSON-native types."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        f = float(obj)
        return f if np.isfinite(f) else str(obj)      # NaN/inf are not valid JSON
    if isinstance(obj, (complex, np.complexfloating)):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, dict):
        # NOTE: non-str keys become strings; ints do NOT survive a round-trip.
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (Path, datetime, date)):
        return str(obj)
    return str(obj)                                    # last resort (circuits, etc.)


def append_json(data: dict, path: str | Path, raw_path : str | Path = RAW_PATH) -> str:
    """Append `data` as the next integer-indexed entry in a single JSON object.

    Creates the file if absent. Returns the index key used. Write is atomic
    (temp file + os.replace), so a crash mid-write cannot truncate the store.
    """
    if not isinstance(data, dict):
        raise TypeError(f"data must be a dict, got {type(data).__name__}")

    path = Path(raw_path + path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists() and path.stat().st_size > 0:
        with path.open("r", encoding="utf-8") as f:
            store = json.load(f)
        if not isinstance(store, dict):
            raise TypeError(f"{path} holds a {type(store).__name__}, not an indexed object")
    else:
        store = {}

    idx = str(max((int(k) for k in store if k.lstrip('-').isdigit()), default=-1) + 1)
    store[idx] = _jsonable(data)

    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(store, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise

    return idx


def run_test(test: callable, n_params: list[tuple], path_name: str | None = None,
             extra_fields: callable = None, test_name=None):
    """Run test(*params) for each param tuple, flatten+append each result to CSV.
    - test may return a dict, or a tuple/list whose first element is a dict
      (the rest is ignored, e.g. a comparison DataFrame you don't want logged).
    - extra_fields(i, params) -> dict, optional. Use this to log the *inputs*
      alongside the result, since the result dict often doesn't echo them back."""
    if path_name is None:
        path_name = timestamp_str()

    for i, params in enumerate(n_params):
        result = test(*params)
        if isinstance(result, (tuple, list)):
            raw = {_i:raw for _i, raw in enumerate(result[1])}
            result = result[0]

        if not isinstance(result, dict):
            raise TypeError(f"test() must return a dict (or tuple/list with a dict "
                             f"first) -- got {type(result)}")



        row = {"index": i}
        if extra_fields is not None:
            row.update(extra_fields(i, params))
        row.update(result)
        append_csv_row(row, path_name + ".csv")

        append_json(raw, path_name + ".json")


    return path_name + ".csv"


def read_csv(path: str, results_path: str = RESULTS_PATH) -> pd.DataFrame:
    return pd.read_csv(Path(results_path) / path)

# ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#
# OTHER DATA COLLECTION STUFF
#
#----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

import struct, hashlib

def generate_seed(*values, bits=32):
    """Deterministic seed from any number of ints/floats.
    Stable across runs and processes (unlike hash()). Order matters."""
    buf = b"".join(struct.pack("<d", float(v) + 0.0) for v in values)
    digest = hashlib.blake2b(buf, digest_size=8).digest()
    return int.from_bytes(digest, "little") % (1 << bits)



H0_THRESHOLD = 0.848663 # Fidelity

def experiment_1_test(lambda_p: float, noise: tuple[float], reps: int, run_index: int):
    H0_accept = 0
    n_indeterminate = 0  # CI straddles tau -- decision still made on point estimate, not a third outcome
    basis = Lambda_to_basis(lambda_p)
    decision_basis = basis < H0_THRESHOLD

    per_run = []

    for i in range(reps):
        seed = generate_seed(lambda_p, noise[1], i)
        print(run_index, i, seed)
        noisy_sampler = make_sampler(noise=noise, seed=seed, shots=1024)
        iqae_raw, comp = IAE_SWAP_wrapper(0.01, 0.05, lambda_p, sampler=noisy_sampler)

        ci_lo, ci_hi = iqae_raw["confidence_interval"]      # bounds on a_hat
        fid_hi, fid_lo = 1 - 2 * ci_lo, 1 - 2 * ci_hi         # a_lo -> F_hi ; a_hi -> F_lo
        f_hat = 1 - 2 * iqae_raw["a_hat"]

        flagged_nonconforming = f_hat < H0_THRESHOLD                     # decision rule: point estimate only
        straddles = (fid_lo < H0_THRESHOLD) and (fid_hi > H0_THRESHOLD)  # diagnostic only -- does not affect tally

        if flagged_nonconforming:
            H0_accept += 1
        if straddles:
            n_indeterminate += 1

        per_run.append({
            "rep": i,
            "seed": seed,
            "a_hat": iqae_raw["a_hat"],
            "a_ci": (ci_lo, ci_hi),
            "f_hat": f_hat,
            "f_ci": (fid_lo, fid_hi),
            "f_ci_halfwidth": (fid_hi - fid_lo) / 2,
            "oracle_queries": iqae_raw.get("oracle_queries"),
            "flagged_nonconforming": flagged_nonconforming,
            "ci_straddles_tau": straddles,
        })

    H0_reject = reps - H0_accept

    confusion_matrix = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
    if decision_basis:
        confusion_matrix["TP"] = H0_accept
        confusion_matrix["FN"] = H0_reject
    else:
        confusion_matrix["FP"] = H0_accept
        confusion_matrix["TN"] = H0_reject

    f_hats = np.array([r["f_hat"] for r in per_run])
    a_hats = np.array([r["a_hat"] for r in per_run])
    halfwidths = np.array([r["f_ci_halfwidth"] for r in per_run])
    oq = np.array([r["oracle_queries"] for r in per_run if r["oracle_queries"] is not None])

    stats = {
        "f_hat_mean": float(np.mean(f_hats)),
        "f_hat_std": float(np.std(f_hats, ddof=1)) if reps > 1 else float("nan"),
        "f_hat_min": float(np.min(f_hats)),
        "f_hat_max": float(np.max(f_hats)),
        "a_hat_mean": float(np.mean(a_hats)),
        "a_hat_std": float(np.std(a_hats, ddof=1)) if reps > 1 else float("nan"),
        "f_ci_halfwidth_mean": float(np.mean(halfwidths)),
        "n_indeterminate_ci": n_indeterminate,
        "oracle_queries_mean": float(np.mean(oq)) if oq.size else None,
        "oracle_queries_total": int(np.sum(oq)) if oq.size else None,
    }

    raw = per_run

    result = {
        "lambda": lambda_p,
        "noise": noise,
        "reps": reps,
        "confusion_matrix": confusion_matrix,
        "stats": stats,
        
    }
    return result, raw

def generate_parameter_row(lambda_values:tuple[float], noise:float, reps:tuple[int]): # lambdas x noise x reps
    params = []
    i=0
    for lam_i, rep_i in zip(lambda_values,reps):
        params.append((lam_i,noise,rep_i,i))
        i+=1
    return params



if __name__ == "__main__":
    sample_params = [(1,2,3),(1,2,4),(1,2,3),(1,2,4),(1,2,3),(1,2,4),(1,2,3),(1,2,4),(1,2,3),(1,2,4),(1,2,3),(1,2,4),(1,2,3),(1,2,4),(1,2,3),(1,2,4),(1,2,3),(1,2,4),(1,2,3),(1,2,4),(1,2,3),(1,2,4),(1,2,3),(1,2,4),(1,2,3),(1,2,4)]
    LAMBDA_VALUES = (0.05, 0.125, 0.19, 0.25, 0.60, 0.90)


    params = generate_parameter_row(LAMBDA_VALUES, 0, (2,2,2,2,3,2))


    run_test(experiment_1_test,params)

    print(params)

    # for i in range (3):
    #     noisy_sampler = make_sampler(p2q=0,seed=i,shots=1024)

    #     estimation = IAE_SWAP_wrapper(0.01, 0.05, 0.19,sampler=noisy_sampler)
    #     print("NOISE FULL -----------------------------")
        


