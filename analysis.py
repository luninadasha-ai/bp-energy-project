#!/usr/bin/env python

"""
    Energy evaluation of the interaction between two chains (A-B) of 2vgb

    1. Load structure + parameters (charges, VdW, solvation) + NACCESS surfaces
    2. Energy functions: electrostatic (Mehler-Solmajer), VdW (Good-Hope
       combination rule), surface based solvation
    3. dG(A-B) = dG_elec + dG_vdw + dG_solv(A-B) - dG_solv(A) - dG_solv(B)
    4. Residue level decomposition and interface defined from distances
    5. Check that the interface contains most of the energy (cut-off scan)
    6. Tables, plots and classification of the interactions
    7. Optional: interface defined from the interaction energy
"""
import argparse                       # reading the command line options
import csv                            # writing the result tables as csv files
import os                             # file names and paths
import sys                            # to modify the module search path

import numpy as np                    # arrays and vectorised maths
import matplotlib                     # plotting library
matplotlib.use('Agg')                 # draw directly to files (no window needed)
import matplotlib.pyplot as plt       # plotting functions

from Bio.PDB.PDBParser import PDBParser       # reads PDB / PDBQT files
from Bio.PDB.NACCESS import NACCESS_atomic    # runs NACCESS: surface of every atom

# forcefield.py is looked for next to this script and in ../NACCESS
_here = os.path.dirname(os.path.abspath(__file__))     # folder of this script
sys.path.insert(0, os.path.join(_here, '..', 'NACCESS'))   # add ../NACCESS to the search path
sys.path.insert(0, _here)                              # add the script folder
from forcefield import VdwParamset                     # class that reads the vdwprm file


# ======================================================================
# 1. Loading the structure
# ======================================================================
def load_pdbqt(pdbqt_path, ff_params, naccess_bin):
    """Load a PDBQT file into a Bio.PDB structure.
    Per atom, xtra holds: 'atom_type', 'charge', 'vdw' (AtomType object)
    and, after NACCESS, 'EXP_NACCESS' (absolute accessible surface, A^2)
    """
    pdb_parser = PDBParser(PERMISSIVE=1)             # parser tolerant to small format problems
    print('Parsing PDB', pdbqt_path)                 # tell which file is being read
    st = pdb_parser.get_structure('STR', pdbqt_path)  # build the Bio.PDB structure

    # Fix atom numbers when they do not start in 1
    i = 1                                            # first serial number
    for at in st.get_atoms():                        # loop over all atoms in file order
        at.serial_number = i                         # renumber 1, 2, 3 ...
        i += 1                                       # next number

    # Getting Charges and Atom type from PDBQT
    params = [{}]                                    # position 0 is a dummy: serial numbers start in 1
    with open(pdbqt_path) as fh:                     # read the PDBQT as plain text
        for line in fh:                              # one line at a time
            line = line.rstrip()                     # remove the end of line
            if line.find('TER') != -1:               # skip TER records from PDBQT
                continue
            params.append({'charge': line[69:76],    # charge columns of the PDBQT
                           'type': line[77:].replace(' ', '')})  # atom type, without spaces

    total_charge = 0.                                # accumulates the net charge
    for at in st.get_atoms():                        # loop over all atoms
        at.xtra['atom_type'] = params[at.serial_number]['type']          # store atom type
        at.xtra['charge'] = float(params[at.serial_number]['charge'])    # store partial charge
        at.xtra['vdw'] = ff_params.at_types[at.xtra['atom_type']]        # store VdW/solvation parameters
        total_charge += at.xtra['charge']            # add to the net charge
    print(f'Total Charge: {total_charge:8.2f}')      # report the net charge

    # Calculating surfaces
    # Srf goes to .xtra['EXP_NACCESS'] field
    NACCESS_atomic(st[0], naccess_binary=naccess_bin)  # run NACCESS on model 0
    return st                                        # structure with all the data in atom.xtra


def split_pdbqt_chains(pdbqt_path, chain_ids, out_path):
    """Write to out_path only the ATOM/HETATM lines of the chains in chain_ids.
       2vgb is a tetramer (A, B, C, D): the A-B complex must contain only A and B,
       otherwise C and D would hide part of the surface of A and B."""
    with open(pdbqt_path) as fin, open(out_path, 'w') as fout:   # input and output files
        for line in fin:                             # one line at a time
            if line[0:6] in ('ATOM  ', 'HETATM') and line[21] in chain_ids:  # atom line of a wanted chain
                fout.write(line)                     # keep it
    return out_path                                  # name of the new file


def chain_arrays(chain):
    """Coordinates and parameters of all atoms of a chain as numpy arrays.
       Returns xyz, q, sigma, epsilon, solvation sigma (fsrf), ASA"""
    atoms = list(chain.get_atoms())                  # all atoms of the chain, in file order
    xyz = np.array([at.coord for at in atoms])       # coordinates (A), shape (n, 3)
    q = np.array([at.xtra['charge'] for at in atoms])         # partial charges
    sig = np.array([at.xtra['vdw'].sig for at in atoms])      # VdW sigma (A)
    eps = np.array([at.xtra['vdw'].eps for at in atoms])      # VdW epsilon (kcal/mol)
    fsrf = np.array([at.xtra['vdw'].fsrf for at in atoms])    # solvation parameter of the atom type
    # Atoms not returned by NACCESS (e.g. hydrogens) get ASA = 0, but count them
    # Biopython stores EXP_NACCESS as a string (e.g. '  10.121'), so convert it
    asa = np.array([float(at.xtra.get('EXP_NACCESS', 0.)) for at in atoms])   # accessible surface (A^2)
    missing = [at for at in atoms if 'EXP_NACCESS' not in at.xtra]            # atoms without surface
    if missing:                                      # warn if there are any
        elements = ', '.join(sorted({at.element for at in missing}))          # which elements
        print(f'WARNING: chain {chain.id}: {len(missing)} atoms without NACCESS '
              f'surface (elements: {elements})')
    return xyz, q, sig, eps, fsrf, asa


# ======================================================================
# 2. Energy functions
# ======================================================================
def pair_distances(xyz_a, xyz_b):
    """Matrix of distances r_ij (A), shape (len(xyz_a), len(xyz_b))"""
    d = xyz_a[:, None, :] - xyz_b[None, :, :]        # difference vector for every i-j pair
    return np.sqrt((d ** 2).sum(axis=-1))            # Euclidean norm of each vector


def ms_dielectric(r):
    """Mehler-Solmajer distance dependent dielectric
       er = A + B / (1 + k exp(-lambda_B * r)),  A = -8.5525, B = eps0 - A
       (equivalent to 86.9525 / (1 + 7.7839 exp(-0.3153 r)) - 8.5525)"""
    A = -8.5525                                      # constant of the M-S equation
    B = 86.9525                                      # eps0 - A, with eps0 = 78.4
    lambda_B = 0.3153                                # decay constant (1/A)
    k = 7.7839                                       # constant of the M-S equation
    return A + B / (1. + k * np.exp(-lambda_B * r))  # dielectric at distance r


def elec_pair_energy(r, q_a, q_b):
    """E_elec,ij = 332.16 * qi * qj / (er(rij) * rij)   [kcal/mol]
       for every pair i (A) - j (B); r is the matrix of distances"""
    qq = q_a[:, None] * q_b[None, :]                 # product of charges for every pair
    return 332.16 * qq / (ms_dielectric(r) * r)      # Coulomb with M-S dielectric


def vdw_pair_energy(r, sig_a, eps_a, sig_b, eps_b):
    """E_vdw,ij = 4 eps_ij [ (sig_ij/rij)^12 - (sig_ij/rij)^6 ]   [kcal/mol]
       Good-Hope combination rule (course sheet): writing the energy as
           A_i A_j / r^12 - C_i C_j / r^6, with A_i = 2 sqrt(eps_i) sig_i^6
                                             and C_i = 2 sqrt(eps_i) sig_i^3
       gives   eps_ij = sqrt(eps_i * eps_j)   and   sig_ij = sqrt(sig_i * sig_j)"""
    eps_ij = np.sqrt(eps_a[:, None] * eps_b[None, :])    # geometric mean of epsilons
    sig_ij = np.sqrt(sig_a[:, None] * sig_b[None, :])    # geometric mean of sigmas
    sr6 = (sig_ij / r) ** 6                              # (sigma/r)^6
    return 4. * eps_ij * (sr6 ** 2 - sr6)                # (sigma/r)^12 = sr6^2


def elec_energy(xyz_a, q_a, xyz_b, q_b, block=500):
    """Total electrostatic energy between chain A and chain B [kcal/mol].
       Atoms of A are processed in blocks to limit memory usage"""
    e = 0.                                           # accumulator
    for i in range(0, len(xyz_a), block):            # first atom of each block of A
        r = pair_distances(xyz_a[i:i + block], xyz_b)         # distances block x all B atoms
        e += np.sum(elec_pair_energy(r, q_a[i:i + block], q_b))   # add the block energy
    return e


def vdw_energy(xyz_a, sig_a, eps_a, xyz_b, sig_b, eps_b, block=500):
    """Total VdW energy between chain A and chain B [kcal/mol] (Good-Hope rule)"""
    e = 0.                                           # accumulator
    for i in range(0, len(xyz_a), block):            # first atom of each block of A
        r = pair_distances(xyz_a[i:i + block], xyz_b)         # distances block x all B atoms
        e += np.sum(vdw_pair_energy(r, sig_a[i:i + block], eps_a[i:i + block],
                                    sig_b, eps_b))            # add the block energy
    return e


def solvation_energy(fsrf, asa):
    """dG_solv = sum_i sigma_i * ASA_i   [kcal/mol]
       sigma_i = solvation parameter of the atom type (fsrf), ASA_i = accessible
       surface of atom i from NACCESS (A^2). All atoms are included."""
    return np.sum(fsrf * asa)                        # weighted sum of surfaces


def interaction_energy(st, st_a, st_b, ch_a, ch_b):
    """Binding energy between chains ch_a and ch_b:
         E_vdw, E_elec : inter-chain terms evaluated in the A-B complex
         dG_solv       : G_solv(complex) - G_solv(A isolated) - G_solv(B isolated)
         dG_bind       = E_vdw + E_elec + dG_solv
       st   : A-B complex, st_a / st_b : isolated chains (own NACCESS run)"""
    # Chains inside the complex
    xyz_a, q_a, sig_a, eps_a, fsrf_a, asa_a = chain_arrays(st[0][ch_a])   # chain A in the complex
    xyz_b, q_b, sig_b, eps_b, fsrf_b, asa_b = chain_arrays(st[0][ch_b])   # chain B in the complex

    # Inter-chain terms
    e_vdw = vdw_energy(xyz_a, sig_a, eps_a, xyz_b, sig_b, eps_b)          # VdW A-B
    e_elec = elec_energy(xyz_a, q_a, xyz_b, q_b)                          # electrostatic A-B

    # Solvation: complex minus isolated chains
    g_complex = solvation_energy(fsrf_a, asa_a) + solvation_energy(fsrf_b, asa_b)  # complex
    _, _, _, _, fsrf_ia, asa_ia = chain_arrays(st_a[0][ch_a])             # chain A alone
    _, _, _, _, fsrf_ib, asa_ib = chain_arrays(st_b[0][ch_b])             # chain B alone
    g_a = solvation_energy(fsrf_ia, asa_ia)          # solvation of A alone
    g_b = solvation_energy(fsrf_ib, asa_ib)          # solvation of B alone
    d_solv = g_complex - g_a - g_b                   # change of solvation on binding

    d_bind = e_vdw + e_elec + d_solv                 # total interaction energy

    print(f'\nInteraction energy chains {ch_a}-{ch_b} (kcal/mol)')
    print(f'  Van der Waals:             {e_vdw:10.2f}')
    print(f'  Electrostatic (M-S):       {e_elec:10.2f}')
    print(f'  Solvation complex:         {g_complex:10.2f}')
    print(f'  Solvation chain {ch_a}:         {g_a:10.2f}')
    print(f'  Solvation chain {ch_b}:         {g_b:10.2f}')
    print(f'  Delta Solvation:           {d_solv:10.2f}')
    print(f'  Total (binding):           {d_bind:10.2f}')
    return {'vdw': e_vdw, 'elec': e_elec, 'solv': d_solv, 'total': d_bind}


# ======================================================================
# 3. Residue level decomposition
# ======================================================================
def chain_residues(chain):
    """Residue index of every atom of a chain (same atom order as chain_arrays),
       residue labels (e.g. ARG123A) and Bio.PDB residue objects"""
    idx, labels, residues = [], [], []               # per atom index, labels, residue objects
    for res in chain.get_residues():                 # loop over residues in order
        if len(res) == 0:                            # ignore residues without atoms
            continue
        idx += [len(labels)] * len(res)              # this residue number, once per atom
        labels.append(f'{res.get_resname()}{res.id[1]}{chain.id}')   # e.g. ARG123A
        residues.append(res)                         # keep the residue object
    return np.array(idx), labels, residues


def residue_pair_energies(xyz_a, q_a, sig_a, eps_a, idx_a, nres_a,
                          xyz_b, q_b, sig_b, eps_b, idx_b, nres_b, block=500):
    """Same energies as elec_energy / vdw_energy, but summed over the atoms of
       each residue pair instead of over the whole chain:
         elec[I,J] = sum_{i in I, j in J} E_elec,ij
         vdw[I,J]  = sum_{i in I, j in J} E_vdw,ij
         dmin[I,J] = min_{i in I, j in J} r_ij     (used to define the interface)
       The sum over the atoms of a residue is done with a matrix product with a
       one-hot matrix (atom -> residue), block by block to save memory."""
    onehot_b = np.zeros((len(idx_b), nres_b))        # atoms of B x residues of B
    onehot_b[np.arange(len(idx_b)), idx_b] = 1.      # 1 where the atom belongs to the residue
    starts_b = np.r_[0, np.flatnonzero(np.diff(idx_b)) + 1]   # first atom of each residue of B
    assert len(starts_b) == nres_b                   # one start per residue

    elec = np.zeros((nres_a, nres_b))                # electrostatic residue x residue
    vdw = np.zeros((nres_a, nres_b))                 # VdW residue x residue
    dmin = np.full((nres_a, nres_b), np.inf)         # minimum distance residue x residue
    for i in range(0, len(xyz_a), block):            # blocks of atoms of A
        sl = slice(i, i + block)                     # atoms of this block
        r = pair_distances(xyz_a[sl], xyz_b)         # distances block x all atoms of B
        e_el = elec_pair_energy(r, q_a[sl], q_b)     # atom-atom electrostatic energies
        e_vd = vdw_pair_energy(r, sig_a[sl], eps_a[sl], sig_b, eps_b)   # atom-atom VdW energies

        onehot_a = np.zeros((r.shape[0], nres_a))    # atoms of the block x residues of A
        onehot_a[np.arange(r.shape[0]), idx_a[sl]] = 1.   # 1 where atom belongs to residue
        elec += onehot_a.T @ (e_el @ onehot_b)       # add atom pairs to their residue pair
        vdw += onehot_a.T @ (e_vd @ onehot_b)        # same for VdW

        rmin_b = np.minimum.reduceat(r, starts_b, axis=1)   # closest atom of each residue of B
        np.minimum.at(dmin, idx_a[sl], rmin_b)       # keep the minimum over the atoms of each residue of A
    return elec, vdw, dmin


def residue_solvation(chain_cplx, chain_free):
    """Solvation term of every residue of a chain:
         dG_solv,I = sum_{k in I} sigma_k * (ASA_k(complex) - ASA_k(chain alone))
       Its sum over the residues of A and B is the Delta Solvation of the complex"""
    at_c = list(chain_cplx.get_atoms())              # atoms of the chain in the complex
    at_f = list(chain_free.get_atoms())              # atoms of the chain alone
    if [a.get_id() for a in at_c] != [a.get_id() for a in at_f]:   # same atoms in the same order?
        raise ValueError('Atoms of the isolated chain do not match those of the complex')
    _, _, _, _, fsrf, asa_c = chain_arrays(chain_cplx)    # parameters and ASA in the complex
    _, _, _, _, _, asa_f = chain_arrays(chain_free)       # ASA of the chain alone
    idx, labels, _ = chain_residues(chain_cplx)           # residue of every atom
    return np.bincount(idx, weights=fsrf * (asa_c - asa_f), minlength=len(labels))  # sum per residue


# ======================================================================
# 4. Interface defined from distances
# ======================================================================
def interface_masks(dmin, cutoff):
    """Residue I of A (J of B) is in the interface if any of its atoms is closer
       than cutoff to any atom of the other chain"""
    contact = dmin <= cutoff                         # True for residue pairs in contact
    return contact.any(axis=1), contact.any(axis=0)  # residues of A, residues of B


def interface_energy(elec, vdw, solv_a, solv_b, mask_a, mask_b):
    """Energy terms restricted to the interface:
         elec, vdw : pairs of interface residues (A interface x B interface)
         solv      : solvation term of the interface residues"""
    e_elec = elec[np.ix_(mask_a, mask_b)].sum()      # electrostatic of interface pairs
    e_vdw = vdw[np.ix_(mask_a, mask_b)].sum()        # VdW of interface pairs
    e_solv = solv_a[mask_a].sum() + solv_b[mask_b].sum()   # solvation of interface residues
    return e_elec, e_vdw, e_solv


def scan_cutoffs(elec, vdw, dmin, solv_a, solv_b, cutoffs):
    """Energy contained in the interface for a list of cut-off distances.
       Rows: (cutoff, n_res_A, n_res_B, E_elec, E_vdw, E_solv, E_total)"""
    rows = []                                        # one row per cut-off
    for c in cutoffs:                                # every cut-off to test
        ma, mb = interface_masks(dmin, c)            # interface residues for this cut-off
        e_el, e_vd, e_so = interface_energy(elec, vdw, solv_a, solv_b, ma, mb)   # energy inside
        rows.append((c, int(ma.sum()), int(mb.sum()), e_el, e_vd, e_so, e_el + e_vd + e_so))
    total = (elec.sum(), vdw.sum(), solv_a.sum() + solv_b.sum())   # energy of all residues, per term
    total = total + (sum(total),)                    # and the total
    return rows, total


def fraction(value, total):
    """value / total (nan if the total is 0)"""
    return value / total if total != 0 else float('nan')


def term_ok(value, total, frac):
    """True if the interface contains the energy term within (1 - frac) of its total
       (two sided: the part left out can also have the opposite sign)"""
    return total == 0 or abs(1. - value / total) <= 1. - frac

# ======================================================================
# 5. Classification of the interactions between a pair of residues
# ======================================================================
SALT_BRIDGE_CUTOFF = 4.0     # A, N(+) ... O(-)
HBOND_H_CUTOFF = 2.5         # A, H(N,O) ... N,O
HYDROPHOBIC_CUTOFF = 4.5     # A, C ... C of hydrophobic side chains
CATION_PI_CUTOFF = 6.0       # A, cation ... ring centroid
PI_PI_CUTOFF = 7.0           # A, ring centroid ... ring centroid

POSITIVE = {'LYS': ['NZ'], 'ARG': ['NE', 'NH1', 'NH2'], 'HIP': ['ND1', 'NE2']}   # charged (+) atoms
NEGATIVE = {'ASP': ['OD1', 'OD2'], 'GLU': ['OE1', 'OE2']}                          # charged (-) atoms
RINGS = {'PHE': ['CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ'],      # atoms of the aromatic rings
         'TYR': ['CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ'],
         'TRP': ['CD2', 'CE2', 'CE3', 'CZ2', 'CZ3', 'CH2'],
         'HIS': ['CG', 'ND1', 'CD2', 'CE1', 'NE2'],
         'HID': ['CG', 'ND1', 'CD2', 'CE1', 'NE2'],
         'HIE': ['CG', 'ND1', 'CD2', 'CE1', 'NE2'],
         'HIP': ['CG', 'ND1', 'CD2', 'CE1', 'NE2']}
HYDROPHOBIC = {'ALA', 'VAL', 'LEU', 'ILE', 'MET', 'PHE', 'TRP', 'PRO'}   # hydrophobic residues
BACKBONE = {'N', 'CA', 'C', 'O', 'OXT'}                                    # backbone atom names


def _elem(at):
    """Element from the atom name (the element column of a PDBQT is the atom type)"""
    return at.get_id().lstrip('0123456789')[0]       # first letter, after removing leading digits


def _group(res, table):
    """Atoms of a residue listed in table (e.g. the charged atoms)"""
    return [res[n] for n in table.get(res.get_resname(), []) if n in res]


def _count_contacts(atoms_a, atoms_b, cutoff):
    """Number of atom pairs closer than cutoff"""
    if not atoms_a or not atoms_b:                   # nothing to compare
        return 0
    d = pair_distances(np.array([a.coord for a in atoms_a]),
                       np.array([b.coord for b in atoms_b]))   # distance matrix
    return int((d <= cutoff).sum())                  # count the close pairs


def _polar_h(res):
    """Hydrogens bound to N or O (parent = closest heavy atom of the residue)"""
    heavy = [a for a in res if _elem(a) != 'H']      # non hydrogen atoms
    out = []                                         # polar hydrogens
    for h in res:                                    # loop over the atoms
        if _elem(h) == 'H' and heavy:                # only hydrogens
            d = [np.linalg.norm(h.coord - a.coord) for a in heavy]   # distance to heavy atoms
            if _elem(heavy[int(np.argmin(d))]) in 'NO':              # closest one is N or O
                out.append(h)
    return out


def _hbonds(res_a, res_b):
    """Number of H-bonds between two residues (polar H ... N/O acceptor), both directions"""
    acc_a = [a for a in res_a if _elem(a) in 'NO']   # possible acceptors in A
    acc_b = [a for a in res_b if _elem(a) in 'NO']   # possible acceptors in B
    return (_count_contacts(_polar_h(res_a), acc_b, HBOND_H_CUTOFF) +    # donors of A, acceptors of B
            _count_contacts(_polar_h(res_b), acc_a, HBOND_H_CUTOFF))     # donors of B, acceptors of A


def _ring_centroid(res):
    """Centre of the aromatic ring of a residue (None if it has no ring)"""
    names = RINGS.get(res.get_resname())             # ring atom names for this residue type
    if names is None or any(n not in res for n in names):   # not aromatic or incomplete
        return None
    return np.mean([res[n].coord for n in names], axis=0)   # mean position of the ring atoms


def _cation_pi(res_cation, res_ring):
    """Number of cationic atoms of res_cation within CATION_PI_CUTOFF of the ring of res_ring"""
    cations = _group(res_cation, POSITIVE)           # positively charged atoms
    centroid = _ring_centroid(res_ring)              # centre of the ring
    if centroid is None or not cations:              # no ring or no cation
        return 0
    return sum(np.linalg.norm(a.coord - centroid) <= CATION_PI_CUTOFF for a in cations)


def _hydrophobic_carbons(res):
    """Side chain carbons of hydrophobic residues"""
    if res.get_resname() not in HYDROPHOBIC:         # not a hydrophobic residue
        return []
    return [a for a in res if _elem(a) == 'C' and a.get_id() not in BACKBONE]


def classify_pair(res_a, res_b, e_elec=0., e_vdw=0.):
    """Type(s) of interaction between two residues, with the number of atom
       contacts. Geometric criteria (cut-offs defined above)."""
    found = []                                       # interaction types detected
    n = (_count_contacts(_group(res_a, POSITIVE), _group(res_b, NEGATIVE), SALT_BRIDGE_CUTOFF) +
         _count_contacts(_group(res_a, NEGATIVE), _group(res_b, POSITIVE), SALT_BRIDGE_CUTOFF))
    if n:                                            # salt bridge: opposite charges, close
        found.append(f'salt bridge ({n})')
    n = _hbonds(res_a, res_b)                        # hydrogen bonds
    if n:
        found.append(f'H-bond ({n})')
    n = _cation_pi(res_a, res_b) + _cation_pi(res_b, res_a)   # cation-pi in both directions
    if n:
        found.append(f'cation-pi ({n})')
    ca, cb = _ring_centroid(res_a), _ring_centroid(res_b)     # ring centres
    if ca is not None and cb is not None and np.linalg.norm(ca - cb) <= PI_PI_CUTOFF:
        found.append('pi-pi')                        # two aromatic rings close
    n = _count_contacts(_hydrophobic_carbons(res_a), _hydrophobic_carbons(res_b),
                        HYDROPHOBIC_CUTOFF)          # apolar side chain carbons in contact
    if n:
        found.append(f'hydrophobic ({n})')
    if not found:                                    # none of the above: name it by the dominant term
        found.append('electrostatic (long range)' if abs(e_elec) > abs(e_vdw)
                     else 'vdW contact')
    return ' + '.join(found)


# ======================================================================
# 6. Tables
# ======================================================================
def top_pairs(elec, vdw, dmin, mask_a, mask_b, labels_a, labels_b,
              residues_a, residues_b, n):
    """The n residue pairs (both in the interface) with the largest |E_elec + E_vdw|"""
    tot = (elec + vdw) * np.outer(mask_a, mask_b)    # pair energy, 0 outside the interface
    rows = []                                        # table rows
    for flat in np.argsort(-np.abs(tot), axis=None)[:n]:     # n largest |energy|
        i, j = np.unravel_index(flat, tot.shape)     # residue of A, residue of B
        rows.append({'res_A': labels_a[i], 'res_B': labels_b[j],
                     'd_min': dmin[i, j], 'E_elec': elec[i, j], 'E_vdw': vdw[i, j],
                     'E_total': tot[i, j],
                     'type': classify_pair(residues_a[i], residues_b[j], elec[i, j], vdw[i, j])})
    return rows


def print_top_table(rows):
    """Print the table of main interactions"""
    print(f"\n{'Res A':<10}{'Res B':<10}{'d_min':>7}{'E_elec':>10}{'E_vdw':>10}{'E_total':>10}  Type")
    for r in rows:
        print(f"{r['res_A']:<10}{r['res_B']:<10}{r['d_min']:7.2f}{r['E_elec']:10.2f}"
              f"{r['E_vdw']:10.2f}{r['E_total']:10.2f}  {r['type']}")


def write_csv(path, rows, fields):
    """Write a list of dictionaries as a csv file"""
    with open(path, 'w', newline='') as fh:          # open the output file
        writer = csv.DictWriter(fh, fieldnames=fields)    # csv writer with the column names
        writer.writeheader()                         # first line: column names
        for r in rows:                               # one line per row
            writer.writerow({k: (f'{v:.3f}' if isinstance(v, float) else v)
                             for k, v in r.items()})  # floats with 3 decimals


# ======================================================================
# 7. Plots
# ======================================================================
def plot_cutoff_scan(rows, total, cutoff, frac, path):
    """Fraction of every energy term inside the interface vs cut-off distance"""
    cuts = [r[0] for r in rows]                      # cut-offs on the x axis
    fig, ax = plt.subplots(figsize=(6.5, 4.2))       # new figure
    # The Total is not plotted: it can be close to 0 (the terms cancel) and then
    # its fraction is meaningless and flattens the other curves
    for k, name in ((3, 'Electrostatic'), (4, 'VdW'), (5, 'Solvation')):
        ax.plot(cuts, [fraction(r[k], total[k - 3]) for r in rows], marker='o', label=name)
    ax.axhspan(frac, 2. - frac, color='grey', alpha=0.2)     # accepted band around 1
    ax.axvline(cutoff, ls=':', c='k')                # cut-off in use
    ax.set_xlabel('Interface cut-off distance (Å)')  # axis labels
    ax.set_ylabel('Fraction of the total energy')
    ax.legend()                                      # curve names
    fig.tight_layout()                               # avoid clipped labels
    fig.savefig(path, dpi=200)                       # save the figure
    plt.close(fig)                                   # free memory


def plot_pair_heatmaps(elec, vdw, labels_a, labels_b, mask_a, mask_b, path):
    """Heatmaps of the energy of the interface residue pairs (blue = favourable)"""
    la = [l for l, m in zip(labels_a, mask_a) if m]  # labels of the interface residues of A
    lb = [l for l, m in zip(labels_b, mask_b) if m]  # labels of the interface residues of B
    fig, axs = plt.subplots(1, 3, figsize=(18, max(5, 0.25 * len(la))))   # three panels
    for ax, (name, mat) in zip(axs, (('Electrostatic', elec), ('VdW', vdw),
                                     ('Electrostatic + VdW', elec + vdw))):
        sub = mat[np.ix_(mask_a, mask_b)]            # only interface residues
        lim = max(np.abs(sub).max(), 1e-9)           # symmetric colour scale around 0
        im = ax.imshow(sub, cmap='coolwarm', vmin=-lim, vmax=lim, aspect='auto')   # draw the matrix
        ax.set_xticks(range(len(lb)))                # one tick per residue of B
        ax.set_xticklabels(lb, rotation=90, fontsize=6)
        ax.set_yticks(range(len(la)))                # one tick per residue of A
        ax.set_yticklabels(la, fontsize=6)
        ax.set_title(f'{name} (kcal/mol)')
        fig.colorbar(im, ax=ax, shrink=0.8)          # colour scale
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_residue_energies(e_a, e_b, labels_a, labels_b, ch_a, ch_b, n, path):
    """Bar chart with the n residues with the largest contribution to the energy"""
    labels = labels_a + labels_b                     # labels of all residues
    e = np.r_[e_a, e_b]                              # energy of all residues
    chain = [ch_a] * len(e_a) + [ch_b] * len(e_b)    # chain of every residue
    order = np.argsort(-np.abs(e))[:n][::-1]         # n largest |e|, smallest first for barh
    fig, ax = plt.subplots(figsize=(6, 0.3 * n + 1.5))
    ax.barh([labels[i] for i in order], [e[i] for i in order],
            color=['tab:blue' if chain[i] == ch_a else 'tab:orange' for i in order])
    ax.axvline(0, c='k', lw=0.5)                     # zero line
    ax.set_xlabel('Energy contribution of the residue (kcal/mol)')
    ax.set_title(f'Chain {ch_a} (blue), chain {ch_b} (orange)')
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ======================================================================
# Main
# ======================================================================
parser = argparse.ArgumentParser(                    # command line parser
    prog='structure_setup',
    description='basic structure setup'
)

parser.add_argument(                                 # NACCESS executable
    '--naccess',
    action='store',
    dest='naccess_bin',
    help='NACCESS binary'
)
parser.add_argument(                                 # VdW parameters file
    '--vdw',
    action='store',
    dest='vdwprm_file',
    help='Vdw parameters'
)
parser.add_argument(                                 # chains of the interaction
    '--chains',
    action='store',
    dest='chains',
    nargs=2,
    default=['A', 'B'],
    help='Chain ids to evaluate the interaction between'
)
parser.add_argument(                                 # interface distance cut-off
    '--cutoff',
    action='store',
    dest='cutoff',
    type=float,
    default=5.0,
    help='Distance cut-off (A) defining the interface: use the one of Step 1'
)
parser.add_argument(                                 # required fraction of the energy
    '--fraction',
    action='store',
    dest='fraction',
    type=float,
    default=0.9,
    help='Fraction of each energy term that the interface has to contain'
)
parser.add_argument(                                 # automatic choice of the cut-off
    '--auto_cutoff',
    action='store_true',
    dest='auto_cutoff',
    help='Use the smallest cut-off of the scan that fulfils --fraction'
)
parser.add_argument(                                 # size of the table of interactions
    '--top',
    action='store',
    dest='top',
    type=int,
    default=15,
    help='Number of residue pairs in the table of main interactions'
)

parser.add_argument('pdbqt_file', help='Input PDBQT', type=open)   # input structure

args = parser.parse_args()                           # read the command line

print("PDBQT File:", args.pdbqt_file.name)           # report the inputs
print("Parameters File:", args.vdwprm_file)

# loading VdW parameters
ff_params = VdwParamset(args.vdwprm_file)            # atom types -> eps, sigma, solvation

# ---- Structures: A-B complex and isolated chains ---------------------------
ch_a, ch_b = args.chains                             # chain ids, A and B by default
pdbqt_path = args.pdbqt_file.name                    # name of the input file
args.pdbqt_file.close()                              # it is read again by name below
prefix = os.path.splitext(pdbqt_path)[0]             # file name without extension
# Only chains A and B in the complex (2vgb has also C and D)
pdbqt_ab = split_pdbqt_chains(pdbqt_path, [ch_a, ch_b], f'{prefix}_{ch_a}{ch_b}.pdbqt')
pdbqt_a = split_pdbqt_chains(pdbqt_path, [ch_a], f'{prefix}_{ch_a}.pdbqt')   # chain A alone
pdbqt_b = split_pdbqt_chains(pdbqt_path, [ch_b], f'{prefix}_{ch_b}.pdbqt')   # chain B alone
st = load_pdbqt(pdbqt_ab, ff_params, args.naccess_bin)       # A-B complex (own NACCESS run)
st_a = load_pdbqt(pdbqt_a, ff_params, args.naccess_bin)      # A alone (own NACCESS run)
st_b = load_pdbqt(pdbqt_b, ff_params, args.naccess_bin)      # B alone (own NACCESS run)

# Simple Example Test for atom fields.
# Choose one atom from the PDB file. st[model][chain_id][res_number][atom_name]
print(vars(st[0]['A'][57]['N']))                     # all the data stored for one atom
print(vars(st[0]['A'][57]['N'].xtra['vdw']))         # its VdW / solvation parameters

# ---- Interaction energy A-B --------------------------------------------------
total = interaction_energy(st, st_a, st_b, ch_a, ch_b)

# ---- Residue level decomposition ---------------------------------------------
idx_a, labels_a, residues_a = chain_residues(st[0][ch_a])    # residue of each atom of A, labels
idx_b, labels_b, residues_b = chain_residues(st[0][ch_b])    # same for B
xyz_a, q_a, sig_a, eps_a, _, _ = chain_arrays(st[0][ch_a])   # arrays of chain A
xyz_b, q_b, sig_b, eps_b, _, _ = chain_arrays(st[0][ch_b])   # arrays of chain B

elec, vdw, dmin = residue_pair_energies(             # residue x residue matrices
    xyz_a, q_a, sig_a, eps_a, idx_a, len(labels_a),
    xyz_b, q_b, sig_b, eps_b, idx_b, len(labels_b))
solv_a = residue_solvation(st[0][ch_a], st_a[0][ch_a])      # solvation term per residue of A
solv_b = residue_solvation(st[0][ch_b], st_b[0][ch_b])      # solvation term per residue of B

# The sum over residue pairs must reproduce the chain level energies
print('\nConsistency check (residue level sums vs chain level energies)')
print(f'  Electrostatic: {elec.sum():10.2f} / {total["elec"]:10.2f}')
print(f'  VdW:           {vdw.sum():10.2f} / {total["vdw"]:10.2f}')
print(f'  Solvation:     {solv_a.sum() + solv_b.sum():10.2f} / {total["solv"]:10.2f}')
assert np.isclose(elec.sum(), total['elec']) and np.isclose(vdw.sum(), total['vdw'])
assert np.isclose(solv_a.sum() + solv_b.sum(), total['solv'])

# ---- Does the interface contain most of the energy? ----------------------------
cutoffs = sorted({3., 4., 5., 6., 7., 8., 9., 10., 12., 15., args.cutoff})   # distances to test
scan, tot_terms = scan_cutoffs(elec, vdw, dmin, solv_a, solv_b, cutoffs)     # energy inside each

print('\nFraction of each energy term contained in the interface')
print(f'(criterion: every term within +-{(1 - args.fraction) * 100:.0f}% of its total; the Total')
print(' column is only informative, it is unstable when the three terms cancel each other)')
print(f"{'cutoff':>7}{'nA':>5}{'nB':>5}{'Elec':>8}{'VdW':>8}{'Solv':>8}{'Total':>8}")
suggested = None                                     # first cut-off that fulfils the criterion
ok_by_cutoff = {}                                    # criterion result for every cut-off
for r in scan:                                       # one line per cut-off
    ok = all(term_ok(r[k], tot_terms[k - 3], args.fraction) for k in (3, 4, 5))   # the 3 terms
    print(f'{r[0]:7.1f}{r[1]:5d}{r[2]:5d}'
          f'{fraction(r[3], tot_terms[0]):8.2f}{fraction(r[4], tot_terms[1]):8.2f}'
          f'{fraction(r[5], tot_terms[2]):8.2f}{fraction(r[6], tot_terms[3]):8.2f}'
          f'{"  <- OK" if ok else ""}')
    ok_by_cutoff[r[0]] = ok                          # remember the result
    if suggested is None and ok:                     # first one that passes
        suggested = r[0]

cutoff = args.cutoff                                 # cut-off used from here on
if ok_by_cutoff[args.cutoff]:                        # the cut-off of Step 1 is enough
    print(f'\nCut-off {args.cutoff} A satisfies the criterion ({args.fraction:.0%})')
elif suggested is None:                              # no cut-off of the scan is enough
    print(f'\nCut-off {args.cutoff} A does NOT satisfy the criterion and no cut-off '
          f'of the scan does: try a larger range')
else:                                                # a larger cut-off is needed
    print(f'\nCut-off {args.cutoff} A does NOT satisfy the criterion ({args.fraction:.0%}); '
          f'first cut-off that does: {suggested} A (use --cutoff {suggested:g} or --auto_cutoff)')
    if args.auto_cutoff:                             # adopt it automatically
        cutoff = suggested
print(f'Cut-off used for the following analysis: {cutoff} A')

mask_a, mask_b = interface_masks(dmin, cutoff)       # interface residues of A and B
e_int = interface_energy(elec, vdw, solv_a, solv_b, mask_a, mask_b)   # energy of the interface
print(f'\nInterface (cut-off {cutoff} A): {mask_a.sum()} residues in {ch_a}, '
      f'{mask_b.sum()} residues in {ch_b}')
print(f"{'':<16}{'Elec':>11}{'VdW':>11}{'Solv':>11}{'Total':>11}")
print(f"{'All residues':<16}{total['elec']:11.2f}{total['vdw']:11.2f}"
      f"{total['solv']:11.2f}{total['total']:11.2f}")
print(f"{'Interface':<16}{e_int[0]:11.2f}{e_int[1]:11.2f}{e_int[2]:11.2f}{sum(e_int):11.2f}")

# ---- Table of main interactions and their classification ---------------------
rows = top_pairs(elec, vdw, dmin, mask_a, mask_b, labels_a, labels_b,
                 residues_a, residues_b, args.top)   # main residue pairs of the interface
print_top_table(rows)                                # show the table
write_csv(f'{prefix}_top_interactions.csv', rows,    # and save it
          ['res_A', 'res_B', 'd_min', 'E_elec', 'E_vdw', 'E_total', 'type'])

# ---- Energy per residue --------------------------------------------------------
e_a, e_b = residue_energies(elec, vdw, solv_a, solv_b)       # share of every residue
res_rows = ([{'residue': l, 'in_interface': bool(m), 'E_residue': e}
             for l, m, e in zip(labels_a, mask_a, e_a)] +
            [{'residue': l, 'in_interface': bool(m), 'E_residue': e}
             for l, m, e in zip(labels_b, mask_b, e_b)])    # one row per residue of A and B
write_csv(f'{prefix}_residue_energies.csv', res_rows,
          ['residue', 'in_interface', 'E_residue'])

# ---- Cut-off scan table and plots ------------------------------------------------
write_csv(f'{prefix}_cutoff_scan.csv',
          [dict(zip(['cutoff', 'n_res_A', 'n_res_B', 'E_elec', 'E_vdw', 'E_solv', 'E_total'], r))
           for r in scan],
          ['cutoff', 'n_res_A', 'n_res_B', 'E_elec', 'E_vdw', 'E_solv', 'E_total'])
plot_cutoff_scan(scan, tot_terms, cutoff, args.fraction, f'{prefix}_cutoff_scan.png')
plot_pair_heatmaps(elec, vdw, labels_a, labels_b, mask_a, mask_b,
                   f'{prefix}_pair_heatmaps.png')
plot_residue_energies(e_a, e_b, labels_a, labels_b, ch_a, ch_b, args.top,
                      f'{prefix}_residue_energies.png')

