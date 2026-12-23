"""KL divergence between two CNRM response distributions."""

import numpy as np
from scipy.special import log_ndtr, ndtr


def censored_normal_kl(
	mean_p: np.ndarray, sd_p: np.ndarray, mean_q: np.ndarray, sd_q: np.ndarray
) -> np.ndarray:
	"""KL(p || q) of two normals censored to [0, 1]: the point masses at 0 and 1 plus the density
	between them. The response scale gives the same value, since p and q share G."""
	a, b = -mean_p / sd_p, (1.0 - mean_p) / sd_p
	zero, one = ndtr(a), ndtr(-b)
	masses = zero * (log_ndtr(a) - log_ndtr(-mean_q / sd_q)) + one * (
		log_ndtr(-b) - log_ndtr((mean_q - 1.0) / sd_q)
	)

	# Moments of z = (y - mean_p) / sd_p over a < z < b. m0 is taken from the nearer tail:
	# 1 - zero - one loses every digit when the mass sits at one end.
	phi_a, phi_b = _phi(a), _phi(b)
	m0 = np.where(a + b > 0.0, ndtr(-a) - one, ndtr(b) - zero)
	m1 = phi_a - phi_b
	m2 = m0 + a * phi_a - b * phi_b
	shift = mean_p - mean_q

	return (
		masses
		+ m0 * np.log(sd_q / sd_p)
		+ ((sd_p / sd_q) ** 2 - 1.0) * m2 / 2.0
		+ shift * (shift * m0 + 2.0 * sd_p * m1) / (2.0 * sd_q**2)
	)


def _phi(z: np.ndarray) -> np.ndarray:
	return np.exp(-(z**2) / 2.0) / np.sqrt(2.0 * np.pi)
