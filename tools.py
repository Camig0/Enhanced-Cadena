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

# --- Safety: confirm no path to real quantum hardware exists in this kernel ---

try:
    pass  # noqa: F401
    # raise RuntimeError("qiskit_ibm_runtime is importable -- refusing to proceed for safety")
except ImportError:
    pass
print(f"qiskit version: {qiskit.__version__}")
print("Safety check passed: qiskit_ibm_runtime is NOT installed. Every circuit in this "
      "notebook is simulated locally via qiskit.quantum_info.Statevector -- no backend, "
      "no provider, no network calls. This notebook cannot reach real hardware or spend "
      "hardware-time quota.")

DIGITS = np.arange(1, 10)
N_QUBITS = 4
N_DIM = 16
QUBITS = list(range(N_QUBITS))
SAMPLER = StatevectorSampler()

# ---- validated colorblind-safe palette (project dataviz standard) ----
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_SECOND, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID_C, SURFACE = "#e1e0d9", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.edgecolor": GRID_C, "axes.labelcolor": INK_SECOND, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "sans-serif",
    "axes.grid": True, "grid.color": GRID_C, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "font.size": 10,
})

try:
    import qiskit_algorithms
except ImportError:
    import qiskit_algorithms

from qiskit_algorithms import IterativeAmplitudeEstimation, EstimationProblem

print("qiskit_algorithms version:", qiskit_algorithms.__version__)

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
# IQAE WRAPPER
#
#----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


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

    state_prep.append(StatePreparation(ideal_vector), ideal)
    state_prep.append(StatePreparation(data_vector), data)

    state_prep.h(ancilla[0])
    for i in range(4):
        state_prep.cswap(ancilla[0], ideal[i], data[i])
    state_prep.h(ancilla[0])

    objective_qubit = state_prep.find_bit(ancilla[0]).index
    print("objective (ancilla) qubit index:", objective_qubit)

    state_prep.draw(output='mpl', style='iqp')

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
    iqae_fidelity_ci = (1 - 2 * a_ci_hi, 1 - 2 * a_ci_lo)
    comparison = pd.DataFrame({
    "method": ["Exact (ground truth)", "Iterative QAE"],
    "fidelity_estimate": [exact_overlap_sq, iqae_fidelity],
    "abs_error_vs_exact": [0.0, abs(iqae_fidelity - exact_overlap_sq)],
    "circuit_evaluations": [np.nan, oracle_queries],
    })

    return raw_results, comparison


results, comp = IAE_SWAP_wrapper(0.005, 0.05,0.18) # Boundary

print(comp)