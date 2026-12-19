"""Run with the compiled MOKIT modules on PYTHONPATH."""
import shutil

import numpy as np
import pytest

from mokit.lib import gaussian, lo, rwgeom, rwwfn
from mokit.lib.wannier import assign_wannier_centers, orbital_moments


def test_cp2k_cell_include(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cell = tmp_path / 'structure.inc'
    cell.write_text('&CELL\n A 10.5 0 0\n B 0 12.5 0\n C 0 0 19.0\n&END CELL\n')
    np.testing.assert_array_equal(rwgeom.read_lat_vec_from_file(cell.name), np.diag([10.5, 12.5, 19.0]))


@pytest.mark.parametrize('n,groups,steps', [(16, 1, 500), (137, 1, 2), (137, 19, 4),
                                           (151, 3, 500)])
def test_dense_matches_serial(n, groups, steps):
    # Include partial row batches, panels and U stripes. Follow the last
    # interleaved case through sparse sweeps all the way to convergence.
    rng = np.random.default_rng(73)
    phase = np.exp(2j*np.pi*rng.random((3, n)))
    ao = np.array([np.diag(v) for v in phase])
    coeff = np.eye(n)
    for group in range(groups):
        idx = np.arange(group, n, groups)
        q, _ = np.linalg.qr(np.eye(idx.size) + 0.03*rng.normal(size=(idx.size, idx.size)))
        coeff[np.ix_(idx, idx)] = q
    moment = rwwfn.ao2mo_zdip(n, n, coeff, ao)
    rotation, converged = lo.berry_dense(n, moment, steps, 1.e-6)
    ref = lo.berry(1, n, n, steps, False, np.array([1, n+1], dtype=np.int32),
                   np.zeros((1, 1)), coeff, ao, 27., 1.e-6)
    if steps == 500:
        assert converged
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(n), rtol=0, atol=1.e-12)
    np.testing.assert_allclose(coeff @ rotation, ref, rtol=0, atol=1.e-10)


def test_complete_ao_contraction():
    rng = np.random.default_rng(21)
    coeff = rng.normal(size=(24, 11))
    # Deliberately different upper and lower triangles.
    ao = rng.normal(size=(3, 24, 24)) + 1j*rng.normal(size=(3, 24, 24))
    expected = np.einsum('ui,xuv,vi->ix', coeff, ao, coeff)
    np.testing.assert_allclose(orbital_moments(coeff, ao), expected, rtol=0, atol=1.e-12)


def test_assignment_across_boundary():
    sites = [[0., 0., 0.]]
    centers = [[9.8, 0., 0.], [5., 5., 5.], [0.4, 0., 0.], [0., 0.1, 0.], [0., 9.9, 0.]]
    box = [10., 10., 10.]
    ids, offsets, delta = assign_wannier_centers(centers, sites, box)
    np.testing.assert_array_equal(ids, [[0, 2, 3, 4]])
    np.testing.assert_allclose(offsets[0, 0], [-0.2, 0., 0.], atol=1.e-14)
    np.testing.assert_allclose(delta, [[0.05, 0., 0.]], atol=1.e-14)
    with pytest.raises(ValueError, match='multiple sites'):
        assign_wannier_centers(centers, sites*2, box)
    with pytest.raises(ValueError, match='3 centers'):
        assign_wannier_centers(centers[:-1], sites, box)


@pytest.fixture
def dimer(tmp_path, monkeypatch):
    pytest.importorskip('pyscf')
    from pyscf import gto, scf
    from mokit.lib.py2fch_direct import fchk

    for program in ('bas_fch2py', 'fch2inp', 'bas_gms2py'):
        if not shutil.which(program):
            pytest.skip(f'{program} is required for the FCH integration test')
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    mol = gto.M(atom="""O 3.00 4.00 5.00
                        H 3.75 4.57 5.00
                        H 2.25 4.57 5.00
                        O 6.10 4.10 5.20
                        H 6.85 4.67 5.20
                        H 5.35 4.67 5.20""", basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run()
    assert mf.converged
    fchk(mf, 'dimer.fch')
    return dict(molden='dimer.molden', old_fch='dimer.fch', box=np.diag([11., 12., 13.]),
                init_guess='input', conv_tol=1.e-6)


@pytest.mark.parametrize('guess', ['atomic', 'input'])
def test_pbc_loc_dimer(dimer, tmp_path, capfd, guess):
    dimer['init_guess'] = guess
    for backend in ('original', 'auto'):
        gaussian.pbc_loc(**dimer, berry_backend=backend, save_lmo=True,
                         wannier_xyz=backend+'.xyz', wannier_npz=backend+'.npz')
    output = capfd.readouterr().out
    assert 'Berry backend: original' in output and 'Berry backend: dense' in output
    assert (tmp_path / 'dimer_LMO.fch').is_file()
    with np.load('auto.npz') as data, np.load('original.npz') as ref:
        for key in ('moment', 'centers', 'variance', 'norms', 'lengths'):
            np.testing.assert_allclose(data[key], ref[key], atol=1.e-9, rtol=0)
        xyz = np.loadtxt('auto.xyz', skiprows=2, usecols=(1, 2, 3))
        np.testing.assert_allclose(xyz, data['centers'], atol=1.e-8, rtol=0)
        moment = np.exp(-2j*np.pi*data['centers']/data['lengths']
                        - 0.5*data['variance']*(2*np.pi/data['lengths'])**2)
        np.testing.assert_allclose(moment, data['moment']/data['norms'][:, None], atol=1.e-12, rtol=0)


@pytest.mark.parametrize('backend', ['auto', 'original'])
def test_no_unconverged_labels(dimer, tmp_path, backend):
    with pytest.raises(RuntimeError, match='did not converge'):
        gaussian.pbc_loc(**dimer, berry_backend=backend, maxcyc=1, save_lmo=True, wannier_npz='bad.npz')
    for name in ('bad.npz', 'dimer_wannier.xyz', 'dimer_LMO.fch'):
        assert not (tmp_path / name).exists()


def test_auto_fallback(dimer, monkeypatch):
    # Stop at the original routine so the DIIS case needs no scratch files.
    class OriginalSelected(Exception):
        pass

    def original(*args):
        raise OriginalSelected

    monkeypatch.setattr(lo, 'berry', original)
    for kwargs in (dict(DIIS=True), dict(dis_tol=0.5), dict(mo_idx=list(range(9)))):
        with pytest.raises(OriginalSelected):
            gaussian.pbc_loc(**dimer, **kwargs)
        with pytest.raises(ValueError, match='Dense Berry requires'):
            gaussian.pbc_loc(**dimer, **kwargs, berry_backend='dense')
