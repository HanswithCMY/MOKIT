"""Periodic moments and equal-weight Wannier centroids for orthorhombic cells."""
import numpy as np


def orbital_moments(coeff, ao):
    """Contract the full complex AO integrals with real Gamma-point orbitals."""
    moment = np.empty((coeff.shape[1], 3), dtype=np.complex128)
    for axis, matrix in enumerate(ao):
        # Real GEMMs keep one AO component in the working set at a time.
        for part, output in ((matrix.real, moment.real), (matrix.imag, moment.imag)):
            product = np.ascontiguousarray(part) @ coeff
            output[:, axis] = np.einsum('ij,ij->j', coeff, product)
    return moment


def save_moments(filename, lengths, centers, moment, norms):
    """Store raw moments and second cumulants for each orbital, in Angstrom units."""
    if not np.all(np.abs(norms - 1.) < 1.e-4):
        raise ValueError('Wannier orbitals are not normalized')
    modulus = np.abs(moment) / norms[:, None]
    if not np.all((modulus > 0.) & (modulus <= 1. + 1.e-12)):
        raise ValueError('Invalid normalized Wannier moment magnitude')
    variance = -2. * np.log(np.minimum(modulus, 1.)) * (lengths / (2.*np.pi))**2
    np.savez(filename, centers=centers, lengths=lengths, moment=moment,
             norms=norms, variance=variance)


def assign_wannier_centers(centers, sites, lengths, *, cutoff=1., n_per_site=4):
    """Group nearby orbital centers at selected sites before averaging.

    Supply Cartesian centers (n,3), site coordinates (m,3) and the three
    orthorhombic box lengths, all in Angstrom. Centers outside every cutoff
    are ignored. Return zero-based orbital indices (m,n_per_site), minimum-
    image offsets (m,n_per_site,3) and the mean offset (m,3) from each site.
    """
    centers = np.asarray(centers, dtype=float)
    sites = np.asarray(sites, dtype=float)
    lengths = np.asarray(lengths, dtype=float)
    if centers.ndim != 2 or sites.ndim != 2 or centers.shape[1] != 3 or sites.shape[1] != 3:
        raise ValueError('Expected Cartesian centers and sites with three columns')
    if lengths.shape != (3,) or not np.all(lengths > 0.) or cutoff <= 0. or n_per_site < 1:
        raise ValueError('Expected three positive lengths, a positive cutoff and a positive site count')
    relative = centers[None, :, :] - sites[:, None, :]
    relative -= lengths * np.rint(relative / lengths)
    inside = np.linalg.norm(relative, axis=2) < cutoff
    shared = np.flatnonzero(inside.sum(axis=0) > 1)
    if shared.size:
        raise ValueError(f'Center {shared[0]} falls within the cutoff of multiple sites')
    counts = inside.sum(axis=1)
    wrong = np.flatnonzero(counts != n_per_site)
    if wrong.size:
        i = wrong[0]
        raise ValueError(f'Site {i} has {counts[i]} centers, expected {n_per_site}')
    site, orbital = np.nonzero(inside)
    offsets = relative[site, orbital].reshape(len(sites), n_per_site, 3)
    return orbital.reshape(len(sites), n_per_site), offsets, offsets.mean(axis=1)
