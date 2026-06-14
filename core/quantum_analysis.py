"""Quantum information analysis module.

Implements quantum-inspired analysis of CLIP feature embeddings using
density matrix formalism, von Neumann entropy, and spectral decomposition.

The feature covariance matrix is normalized into a density matrix rho,
from which quantum information metrics are computed:

    rho = Sigma / Tr(Sigma)

    Von Neumann entropy:  S(rho) = -Tr(rho @ log(rho))
                            = -sum(lambda_i * log(lambda_i))

    where lambda_i are the eigenvalues of rho.

    Purity:  mu(rho) = Tr(rho^2) = sum(lambda_i^2)

    Effective rank:  R_eff = exp(S(rho))
"""

import logging
from dataclasses import dataclass

import numpy as np
from scipy import linalg

from config import QUANTUM_REGULARIZATION

logger = logging.getLogger(__name__)


@dataclass
class QuantumAnalysisResult:
    """Container for quantum analysis results.

    Attributes:
        density_matrix: The normalized density matrix rho.
        eigenvalues: Eigenvalues of rho (spectral decomposition).
        eigenvectors: Corresponding eigenvectors (columns).
        von_neumann_entropy: S(rho) = -Tr(rho log rho).
        purity: Tr(rho^2), ranges from 1/d (maximally mixed) to 1 (pure).
        effective_rank: exp(S(rho)), effective number of dominant components.
        participation_ratio: 1/Tr(rho^2), inverse purity.
    """

    density_matrix: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    von_neumann_entropy: float
    purity: float
    effective_rank: float
    participation_ratio: float


def build_density_matrix(covariance_matrix: np.ndarray) -> np.ndarray:
    """Normalize a covariance matrix into a quantum density matrix.

    Performs: rho = Sigma / Tr(Sigma)

    A density matrix rho satisfies:
        - rho is Hermitian (symmetric for real matrices)
        - rho is positive semi-definite
        - Tr(rho) = 1

    Args:
        covariance_matrix: Real symmetric positive semi-definite matrix.

    Returns:
        Normalized density matrix with unit trace.

    Raises:
        ValueError: If the trace is zero or the matrix is not square.
    """
    if covariance_matrix.ndim != 2:
        raise ValueError("Covariance matrix must be 2-dimensional")
    if covariance_matrix.shape[0] != covariance_matrix.shape[1]:
        raise ValueError("Covariance matrix must be square")

    trace = np.trace(covariance_matrix)

    if abs(trace) < QUANTUM_REGULARIZATION:
        raise ValueError("Covariance matrix has zero trace; cannot normalize")

    # rho = Sigma / Tr(Sigma)
    density_matrix = covariance_matrix / trace
    return density_matrix


def spectral_decomposition(
    density_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Perform spectral decomposition of a density matrix.

    Decomposes rho = sum_i lambda_i |v_i><v_i| where lambda_i are
    eigenvalues and |v_i> are eigenvectors.

    Args:
        density_matrix: Hermitian density matrix.

    Returns:
        Tuple of (eigenvalues, eigenvectors) where eigenvalues are sorted
        in descending order and eigenvectors are column vectors.
    """
    # eigh for symmetric/Hermitian matrices, returns sorted ascending
    eigenvalues, eigenvectors = linalg.eigh(density_matrix)

    # Clip small negative values from numerical noise
    eigenvalues = np.clip(eigenvalues, 0.0, None)

    # Sort descending
    sort_indices = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[sort_indices]
    eigenvectors = eigenvectors[:, sort_indices]

    return eigenvalues, eigenvectors


def compute_von_neumann_entropy(eigenvalues: np.ndarray) -> float:
    """Compute the von Neumann entropy from eigenvalues.

    S(rho) = -Tr(rho @ log(rho)) = -sum_i (lambda_i * log(lambda_i))

    Uses natural logarithm (base e). Zero eigenvalues contribute 0
    to the sum (by convention 0 * log(0) = 0).

    Args:
        eigenvalues: 1-D array of non-negative eigenvalues summing to 1.

    Returns:
        Von Neumann entropy (non-negative scalar).
    """
    # Filter out zero/near-zero eigenvalues to avoid log(0)
    nonzero_mask = eigenvalues > QUANTUM_REGULARIZATION
    lambda_nonzero = eigenvalues[nonzero_mask]

    # S = -sum(lambda * ln(lambda))
    entropy = -np.sum(lambda_nonzero * np.log(lambda_nonzero))
    return float(entropy)


def compute_purity(eigenvalues: np.ndarray) -> float:
    """Compute the purity of a quantum state.

    Purity = Tr(rho^2) = sum_i (lambda_i^2)

    Ranges from 1/d (maximally mixed state) to 1 (pure state),
    where d is the dimension of the Hilbert space.

    Args:
        eigenvalues: 1-D array of density matrix eigenvalues.

    Returns:
        Purity value in [1/d, 1].
    """
    return float(np.sum(eigenvalues ** 2))


def compute_effective_rank(eigenvalues: np.ndarray) -> float:
    """Compute the effective rank (exp entropy) of the density matrix.

    R_eff = exp(S(rho))

    Equals 1 for a pure state and d (full rank) for a maximally mixed state.

    Args:
        eigenvalues: 1-D array of density matrix eigenvalues.

    Returns:
        Effective rank (>= 1).
    """
    entropy = compute_von_neumann_entropy(eigenvalues)
    return float(np.exp(entropy))


def compute_participation_ratio(eigenvalues: np.ndarray) -> float:
    """Compute the participation ratio (inverse purity).

    PR = 1 / Tr(rho^2) = 1 / sum(lambda_i^2)

    A rough measure of how many eigenstates significantly contribute.

    Args:
        eigenvalues: 1-D array of density matrix eigenvalues.

    Returns:
        Participation ratio (>= 1).
    """
    purity = compute_purity(eigenvalues)
    if purity < QUANTUM_REGULARIZATION:
        return float("inf")
    return float(1.0 / purity)


def analyze(covariance_matrix: np.ndarray) -> QuantumAnalysisResult:
    """Run the full quantum analysis pipeline on a covariance matrix.

    Steps:
        1. Normalize covariance matrix into density matrix rho = Sigma / Tr(Sigma)
        2. Spectral decomposition: rho = V @ diag(lambda) @ V^T
        3. Compute von Neumann entropy: S = -sum(lambda * ln(lambda))
        4. Compute purity: mu = sum(lambda^2)
        5. Compute effective rank: R_eff = exp(S)
        6. Compute participation ratio: PR = 1/mu

    Args:
        covariance_matrix: Real symmetric positive semi-definite matrix
            from CLIP feature embeddings.

    Returns:
        QuantumAnalysisResult with all computed metrics.
    """
    density_matrix = build_density_matrix(covariance_matrix)
    eigenvalues, eigenvectors = spectral_decomposition(density_matrix)

    von_neumann_entropy = compute_von_neumann_entropy(eigenvalues)
    purity = compute_purity(eigenvalues)
    effective_rank = compute_effective_rank(eigenvalues)
    participation_ratio = compute_participation_ratio(eigenvalues)

    logger.info(
        "Quantum analysis: S=%.4f, purity=%.4f, R_eff=%.2f",
        von_neumann_entropy,
        purity,
        effective_rank,
    )

    return QuantumAnalysisResult(
        density_matrix=density_matrix,
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        von_neumann_entropy=von_neumann_entropy,
        purity=purity,
        effective_rank=effective_rank,
        participation_ratio=participation_ratio,
    )


def analyze_from_embeddings(embeddings: np.ndarray) -> QuantumAnalysisResult:
    """Convenience function: build covariance from embeddings then analyze.

    Args:
        embeddings: 2-D array of shape (n_samples, embedding_dim).

    Returns:
        QuantumAnalysisResult with all computed metrics.
    """
    mean = embeddings.mean(axis=0)
    centered = embeddings - mean
    n = embeddings.shape[0]
    covariance = (centered.T @ centered) / n
    return analyze(covariance)
