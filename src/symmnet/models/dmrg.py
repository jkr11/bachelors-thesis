import numpy as np

from symmnet.categories import SU2, unit_space, Space
from symmnet.tensor_v2 import SymmetricTensor, draw, FusionTree, Edge, NodeType

def identity_mpos(n_sites: int, phys:Space, cat=None):
  cat = cat or SU2()
  one = unit_space(cat)
  return [SymmetricTensor(cat, [one, phys], [phys, one], fill="ones") for _ in range(n_sites)]

def trivial_left(cat) -> SymmetricTensor:
  one = unit_space(cat)
  return SymmetricTensor(cat, [one], [one, one], fill="ones")  # beta -> (kappa, omega)

def trivial_right(cat) -> SymmetricTensor:
  one = unit_space(cat)
  return SymmetricTensor(cat, [one, one], [one], fill="ones")  # (ket, w) -> bra

# update the left env tensor L[i] with A, W, and At
def update_left(L: SymmetricTensor, A: SymmetricTensor, W: SymmetricTensor, i:int) -> SymmetricTensor:
  print(f"Update {i} ++------------------------------------------------------------------------------++")
  tr = lambda t: t.fusion_tree
  assert len(tr(L).domain) == 1 and len(tr(L).codomain) == 2, "L must be beta -> (kappa, omega)"
  kappa, omega = tr(L).codomain
  #print("L: ", L)
  #print("A: ", A)
  #print("W :", W)
  #print(L.domain)
  #print(L.codomain)
  #print(tr(L).nodes)
  X = L.contract(W, [omega], [tr(W).domain[0]], prefix_other=f"w{i}:")
  cod = tr(X).codomain 
  #X.align("left")
  #X.fmove(Edge("w:coupled", None))
  #print(f"X{i}: ", X)
  #print(X.codomain)
  #print(tr(X).nodes)
  #print(draw(tr(X)))

  #print(draw(tr(A)))
  X = X.contract(A, [cod[0], cod[1]], list(A.domain), prefix_other=f"a{i}:")
  Ad = A.conjugate() # TODO: rn adjoint
  #print(f"Xw{i}", X)
  X = X.contract(Ad, list(tr(X).domain), list(tr(Ad).codomain), prefix_other=f"b{i}:")

  #print(f"Xwa{i}:", X)
  #print(X)
  return X

def update_right(R:SymmetricTensor, A:SymmetricTensor, W:SymmetricTensor, i:int) -> SymmetricTensor:
  X = A.contract(R, [A.codomain[0]], [R.domain[0]], prefix_other=f"r{i}:")
  X = X.contract(W, list(X.domain[1:3]), list(W.codomain), prefix_other=f"w{i}:")
  X.bend_leg(X.domain[-1], "right")
  Ad = A.conjugate()
  Ad.bend_leg(Ad.codomain[-1], "right")
  return X.contract(Ad, list(X.codomain), list(Ad.domain), prefix_other=f"b{i}:")

# Build H_eff without the last tensor Ad
def build_local_hamiltonian(R:SymmetricTensor, L:SymmetricTensor, A:SymmetricTensor, W:SymmetricTensor) -> SymmetricTensor:
  X = A.contract(R, [A.codomain[0]], [R.domain[0]], prefix_other=f"r:")
  X = X.contract(W, list(X.domain[1:3]), list(W.codomain), prefix_other="w:")
  return X.contract(L, list(X.domain[0:2]), list(L.codomain), prefix_other="l:")

# merges two mpo tensors for a combined tensor with physical spaces (p1,p2) and (p3,p4)
def merge_mpo_tensors(L:SymmetricTensor, R:SymmetricTensor) -> SymmetricTensor:
  assert L.ndim == 4 and R.ndim == 4
  X = L.contract(R, [L.codomain[-1]] , [R.domain[0]], prefix_other="r:")
  bm = next(e for e in X.fusion_tree.internal_edges if e.id == L.codomain[1].id)

  X.fmove(bm) # TODO: align must get this
  #print(draw(X.fusion_tree))
  #print(X.codomain)
  p1,p2 = X.domain[1], X.domain[2]
  X._make_adjacent(p1,p2)
  X.fuse_legs(p1,p2)
  #print(draw(X.fusion_tree))
  p3,p4 = X.codomain[0], X.codomain[1]
  X._make_adjacent(p3,p4)
  X.fuse_legs(p3,p4)
  #print(draw(X.fusion_tree))
  return X

# merge two mps-tensors into one with a combined physical site (pl,pr)
def merge_mps_tensors(L:SymmetricTensor, R:SymmetricTensor) -> SymmetricTensor:
  X = L.contract(R, [L.codomain[-1]], [R.domain[0]], prefix_other="r:")
  #print(draw(X.fusion_tree))
  p1,p2 = X.domain[1],X.domain[2]
  X._make_adjacent(p1,p2)
  X.fuse_legs(p1,p2)
  #print(draw(X.fusion_tree)) # TODO: make draw a debug level for all ops as a decorator
  return X

from .dmrg_util import inner_product

def inner(B:SymmetricTensor, A:SymmetricTensor): #TODO: make swapped
  return inner_product(B,A)

def norm(A) -> float:
  return float(np.sqrt(np.real(inner(A,A))))

def lanczos(R:SymmetricTensor,L:SymmetricTensor,A0:SymmetricTensor,W:SymmetricTensor, max_iter:int=20,tol=1e-12) -> tuple[float, SymmetricTensor]:
  n0 = norm(A0)

  qs = [A0 * (1.0/n0)]
  aa,bb = [],[]
  for k in range(max_iter):
    q = qs[k]
    w = build_local_hamiltonian(R,L,qs[k],W)
    if k > 0: w = w - qs[k-1] * bb[-1]
    a = float(np.real(inner(qs[k], w)))
    aa.append(a)
    w = w - qs[k] * a
    b = norm(w)
    if b < tol or k+1 == max_iter: break
    bb.append(b)
    qs.append(w * (1.0/b))
  T = np.diag(aa)
  if bb:
    off = np.array(bb, dtype=float)
    T = T + np.diag(off, 1) + np.diag(off, -1)
  evals, evecs = np.linalg.eigh(T)

  A_opt = qs[0] * evecs[0, 0]
  for j in range(1, len(qs)):
    A_opt = A_opt + qs[j] * evecs[j, 0]
  return float(evals[0]), A_opt

from symmnet.models.mps import _orhto_left, _ortho_right


def dmrg_one_site(mpos:list[SymmetricTensor],maxsweeps:int=10,tol:float=1e-12) -> list[SymmetricTensor]:
  n = len(mpos)
  cat = mpos[0].cat
  mps = build_full_mps(cat, n, mpos[0].domain[1].space, "random")
  print([A.codomain[0].space for A in mps])
  R,L = [None] * n, [None] * n
  R[n-1],L[0] = trivial_right(cat),trivial_left(cat)
  for i in range(n-1,0,-1):
    mps[i-1],mps[i] = _ortho_right(mps[i-1],mps[i])
    R[i-1] = update_right(R[i], mps[i], mpos[i], i)
  print("Passed ortho")
  EE = []
  for sweep in range(maxsweeps):
    print("Sweep:", sweep)
    for j in range(n-1):
      mps[j].collapse_unit_nodes()
      E, Ao = lanczos(R[j],L[j],mps[j],mpos[j])
      mps[j] = Ao
      mps[j],mps[j+1] = _orhto_left(mps[j],mps[j+1])
      L[j+1] = update_left(L[j],mps[j],mpos[j],j)

    for j in range(n-1,0,-1): # -> 2 really?? no
      mps[j].collapse_unit_nodes()
      E, Ao = lanczos(R[j],L[j],mps[j],mpos[j])
      mps[j] = Ao
      mps[j-1],mps[j] = _ortho_right(mps[j-1],mps[j])
      R[j-1] = update_right(R[j],mps[j],mpos[j],j)

    EE.append(E)
    print(f"sweep {sweep}: E = {E:.12f}")
    if len(EE) > 1 and abs(EE[-1] - EE[-2]) < tol:
      break
  return mps

def dmrg_two_site(mps:list[SymmetricTensor],mpos:list[SymmetricTensor],maxsweeps:int=10,tol:float=1e-12):
  ... 

def expectation(mps:list[SymmetricTensor], mpos:list[SymmetricTensor]) -> complex:
  """<psi|O|psi>"""
  L = trivial_left(mps[0].fusion_tree.category)
  for i, (A, W) in enumerate(zip(mps, mpos)):
    L = update_left(L, A, W, i)
  blocks = L.blocks
  assert len(blocks) == 1
  (block,) = blocks.values()
  return complex(block.reshape(()))

def energy(mps, mpos, ids) -> complex:
  """<psi|H|psi> / <psi|psi>."""
  norm = expectation(mps, ids)
  h_exp = expectation(mps, mpos)
  print(f"norm={norm}, <H>={h_exp}, E={h_exp / norm}")
  return h_exp/norm

from symmnet.models.hamiltonians import mkXXX, Fib, mkGoldenChain
from symmnet.models.mps import build_full_mps, singlet_chain_mps
if __name__ == "__main__":
  n_sites = 12
  mpot = mkGoldenChain.chain(n_sites)
  opt = dmrg_one_site(mpot, maxsweeps=5)
  #print([o.__str__() for o in opt])
  #print([A.codomain[0].space for A in opt])

  ids = identity_mpos(n_sites, Fib().space({Fib.TAU:1}), Fib())
  #print(opt[1].fusion_tree.nodes)
  #ids = identity_mpos(n_sites, SU2().space({1:1}), SU2())
  print(energy(opt, mpot, ids))
  #mpst = build_full_mps(SU2(), n_sites, SU2().space([1]))
#
  ##mpst = singlet_chain_mps(n_sites, SU2())
  ##mpst = build_full_mps(Fib(), n_sites, Fib().space([Fib.TAU]))
  ##print(mpst)
  ##mpot = mkGoldenChain.chain(n_sites)
  ##ids = identity_mpos(n_sites, Fib().space({Fib.TAU:1}), Fib())
  #ids = identity_mpos(n_sites, SU2().space({1:1}), SU2())
  ##print(mpot)
  #print(energy(mpst,mpot, ids))
  #print(merge_mps_tensors(mpst[3],mpst[4]))
  #print(merge_mpo_tensors(mpot[3],mpot[4]))
