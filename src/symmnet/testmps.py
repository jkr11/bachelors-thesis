from __future__ import annotations

import numpy as np

from symmnet.categories import SU2
from symmnet.tensor_v2 import SymmetricTensor, charge_key

SPIN_HALF = 1
START, END = 0, 1
ABSORB = -0.75


def _bond_spaces(cat, phys, n_sites: int, chi: int | None = None):
  def cap(space):
    if chi is None:
      return space
    return cat.space({s: min(space.degeneracy(s), chi) for s in space.sectors})

  unit = cat.space([cat.unit()])
  mid = n_sites // 2

  cur = unit
  left = [cur] + [cur := cap(cur * phys) for _ in range(mid)]

  phys_dual = phys.dual()
  cur_r = unit
  right = [cur_r] + [cur_r := cap(cur_r * phys_dual) for _ in range(n_sites - mid)]

  mid_degs = {
    s: min(left[-1].degeneracy(s), right[-1].degeneracy(s))
    for s in left[-1].sectors
    if s in right[-1].sectors
  }
  if not mid_degs:
    raise ValueError(
      f"no common sector at midpoint bond {mid}: use an even number of sites for trivial boundary bonds"
    )
  return left[:-1] + [cat.space(mid_degs)] + right[-2::-1]


def mps(n_sites: int, chi: int | None = None, fill: str = "random", cat=None):
  cat = cat or SU2()
  phys = cat.space([SPIN_HALF])
  bonds = _bond_spaces(cat, phys, n_sites, chi=chi)
  return [SymmetricTensor(cat, [bonds[i], phys], [bonds[i + 1]], fill=fill) for i in range(n_sites)]

def random_mps(n_sites: int, chi: int | None = None, cat=None):
  return mps(n_sites, chi=chi, fill="random", cat=cat)

def singlet_chain_mps(n_sites: int, cat=None):
  """Nearest-neighbour singlets on (0,1), (2,3"""
  if n_sites % 2:
    raise ValueError("singlet chain needs even #sites")
  cat = cat or SU2()
  phys, singlet, half = cat.space([SPIN_HALF]), cat.space([0]), cat.space([SPIN_HALF])
  return [
    SymmetricTensor(cat, [singlet if i % 2 == 0 else half, phys], [half if i % 2 == 0 else singlet], fill="ones")
    for i in range(n_sites)
  ]
from symmnet.categories import Space

def construct_xxx_mpo(cat: SU2 | None = None, J: float = 1.0, absorb: float = -0.75) -> SymmetricTensor:
  cat = cat or SU2()
  phys_space = Space(cat, {1: 1})
  bond_space = Space(cat, {0: 2, 2: 1})
  domain = (Edge("bl", bond_space), Edge("pb", phys_space))
  codomain = (Edge("pt", phys_space), Edge("br", bond_space))

  tensor = SymmetricTensor(cat, domain, codomain)
  tree = tensor.fusion_tree
  c = J * absorb
  blocks = {}
  for assignment in tree.charge_assignments():
    outer = tuple(assignment[e] for e in tree.boundary)
    internal = tuple(assignment[e] for e in tree.internal_edges)
    key = charge_key(assignment)

    if outer == (0, 1, 1, 0) and internal == (1,):
      blocks[key] = np.array([[[[1.0, 0.0]]], [[[0.0, 1.0]]]], dtype=complex)
    elif outer == (0, 1, 1, 2) and internal == (1,):
      blocks[key] = np.array([[[[1.0]]], [[[0.0]]]], dtype=complex)
    elif outer == (2, 1, 1, 0) and internal == (1,):
      blocks[key] = np.array([[[[0.0, c]]]], dtype=complex)  # 0.0 (not 1.0) in START slot
    elif outer == (2, 1, 1, 2) and internal in ((1,), (3,)):
      blocks[key] = np.array([[[[0.0]]]], dtype=complex)

  tensor.blocks = blocks
  return tensor


def construct_xxx_left_right_mpos(
  cat: SU2 | None = None,
  J: float = 1.0,
  absorb: float = -0.75,
) -> tuple[SymmetricTensor, SymmetricTensor]:
  cat = cat or SU2()
  phys_space = Space(cat, {1: 1})
  trivial_space = Space(cat, {0: 1})
  bond_space = Space(cat, {0: 2, 2: 1})
  c = J * absorb

  left = SymmetricTensor(
    cat,
    (Edge("bl", trivial_space), Edge("pb", phys_space)),
    (Edge("pt", phys_space), Edge("br", bond_space)),
  )
  blocks = {}
  for assignment in left.fusion_tree.charge_assignments():
    outer = tuple(assignment[e] for e in left.fusion_tree.boundary)
    internal = tuple(assignment[e] for e in left.fusion_tree.internal_edges)
    key = charge_key(assignment)

    if outer == (0, 1, 1, 0) and internal == (1,):
      blocks[key] = np.array([[[[1.0, 0.0]]]], dtype=complex)
    elif outer == (0, 1, 1, 2) and internal == (1,):
      blocks[key] = np.array([[[[1.0]]]], dtype=complex)
  left.blocks = blocks

  right = SymmetricTensor(
    cat,
    (Edge("bl", bond_space), Edge("pb", phys_space)),
    (Edge("pt", phys_space), Edge("br", trivial_space)),
  )
  blocks = {}
  for assignment in right.fusion_tree.charge_assignments():
    outer = tuple(assignment[e] for e in right.fusion_tree.boundary)
    internal = tuple(assignment[e] for e in right.fusion_tree.internal_edges)
    key = charge_key(assignment)

    if outer == (0, 1, 1, 0) and internal == (1,):
      blocks[key] = np.array([[[[0.0]]], [[[1.0]]]], dtype=complex)
    elif outer == (2, 1, 1, 0) and internal == (1,):
      blocks[key] = np.array([[[[c]]]], dtype=complex)
  right.blocks = blocks

  return left, right

from symmnet.categories import Fib

def heisenberg_mpos(
  n_sites: int,
  cat: SU2 | None = None,
  J: float = 1.0,
  absorb: float = -0.75,
) -> list[SymmetricTensor]:
  cat = cat or SU2()
  left, right = construct_xxx_left_right_mpos(cat=cat, J=J, absorb=absorb)
  bulk = [construct_xxx_mpo(cat=cat, J=J, absorb=absorb) for _ in range(n_sites - 2)]
  return [left, *bulk, right]

def identity_mpos(n_sites: int, cat=None):
  cat = cat or SU2()
  phys, one = cat.space([SPIN_HALF]), cat.space([0])
  return [SymmetricTensor(cat, [one, phys], [phys, one], fill="ones") for _ in range(n_sites)]


def trivial_left(cat) -> SymmetricTensor:
  one = cat.space([0])
  return SymmetricTensor(cat, [one], [one, one], fill="ones")  # beta -> (kappa, omega)

def trivial_right(cat) -> SymmetricTensor:
  one = cat.space([0])
  return SymmetricTensor(cat, [one,one], [one], fill="ones" ) #(bra, b) -> ket
from symmnet.fusiontree_v2 import draw, Edge

# update the left env tensor L[i] with A, W, and At
def update_left(L: SymmetricTensor, A: SymmetricTensor, W: SymmetricTensor, i:int) -> SymmetricTensor:
  print(f"Update {i} ++------------------------------------------------------------------------------++")
  tr = lambda t: t.fusion_tree
  
  assert len(tr(L).domain) == 1 and len(tr(L).codomain) == 2, "L must be beta -> (kappa, omega)"
  kappa, omega = tr(L).codomain
  print("L: ", L)
  print("A: ", A)
  print("W :", W)
  #print(L.domain)
  #print(L.codomain)
  #print(tr(L).nodes)
  X = L.contract(W, [omega], [tr(W).domain[0]], prefix_other=f"w{i}:")
  cod = tr(X).codomain 
  X.align("left")
  #X.fmove(Edge("w:coupled", None))
  print(f"X{i}: ", X)
  #print(X.codomain)
  #print(tr(X).nodes)
  print(draw(tr(X)))
  print(draw(tr(A)))
  X = X.contract(A, [cod[0], cod[1]], list(A.domain), prefix_other=f"a{i}:")
  Ad = A.conjugate() # TODO: rn adjoint
  print(f"Xw{i}", X)
  X = X.contract(Ad, list(tr(X).domain), list(tr(Ad).codomain), prefix_other=f"b{i}:")

  print(f"Xwa{i}:", X)
  #print(X)
  return X

def expectation(mps:list[SymmetricTensor], mpos:list[SymmetricTensor]) -> complex:
  """<psi|O|psi>"""
  L = trivial_left(mps[0].fusion_tree.category)
  for i, (A, W) in enumerate(zip(mps, mpos)):
    L = update_left(L, A, W, i)
  blocks = L.blocks
  assert len(blocks) == 1, "should be one block"
  (block,) = blocks.values()
  assert block.size == 1, f"not a scalar has shape: {block.shape}"
  return complex(block.reshape(()))


def energy(mps, mpos) -> tuple[complex, complex]:
  """<psi|H|psi> / <psi|psi>."""
  cat = mps[0].fusion_tree.category
  norm = expectation(mps, identity_mpos(len(mps), cat))
  return expectation(mps, mpos)/norm, norm


# Source - https://stackoverflow.com/a/45669280
# Posted by Alexander C, modified by community. See post 'Timeline' for change history
# Retrieved 2026-12-25, License - CC BY-SA 4.0

import os, sys

class HiddenPrints:
    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, 'w')

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout


def check_singlet_chain(sizes=[16,24, 32, 48, 64, 128, 256], J:float=1.0, tol:float=1e-9) -> dict:
  results = {}
  prints = []
  for n in sizes:
    print(n)
    start = perf_counter()
    with HiddenPrints():
      e, norm = energy(random_mps(n), heisenberg_mpos(n, J=J))
    end = perf_counter() - start
    print(end)
    expected = -0.375 * n * J
    results[n] = (e, norm)
    res = f"N={n}: E={e:.6f}  expected {expected:.6f}  {'ok' if abs(e - expected) < tol else 'MISSMATCH'}"
    prints.append(res)
  print(prints)
  return results

from time import perf_counter

if __name__ == "__main__":
  check_singlet_chain()