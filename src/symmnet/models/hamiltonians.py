from symmnet.categories import SU2, Fib, FusionCategory, Space, unit_space
from symmnet.tensor_v2 import SymmetricTensor
from symmnet.fusiontree_v2 import Edge

import numpy as np

def fib_two_site_tensor(a:complex, b:complex) -> SymmetricTensor:
  fib = Fib()
  tau = Fib.TAU
  V = fib.space(sectors = {tau:1})
  tensor = SymmetricTensor(fib, [V,V],[V,V], fill="zeros", dtype=complex)
  print(tensor)
  tensor.set_block((tau,tau,tau,tau),(Fib.VAC,), np.array(a).reshape((1,1,1,1)))
  tensor.set_block((tau,tau,tau,tau),(tau,), np.array(b).reshape((1,1,1,1)))
  print(tensor)
  return tensor

def construct_golden_chain_two_sites():
  return fib_two_site_tensor(-1.0, 0)

def su2_two_site_tensor(a:complex, b:complex) -> SymmetricTensor:
  su2 = SU2()
  oh = 1
  V = su2.space([1]) # V_{1/2}
  tensor = SymmetricTensor(su2, [V,V],[V,V], fill="zeros", dtype=complex)
  print(tensor.fusion_tree.charge_assignments())
  tensor.set_block((oh,oh,oh,oh),(0,), np.array(a).reshape((1,1,1,1)))
  tensor.set_block((oh,oh,oh,oh),(2,), np.array(b).reshape((1,1,1,1)))
  print(tensor)
  return tensor

def xxx_two_sites(J:float=1.0):
  return su2_two_site_tensor(-3/4, 1/4)

def construct_empty_mpo(cat:FusionCategory,phys_space:Space,bond_left:Space,bond_right:Space) -> SymmetricTensor:
  tensor = SymmetricTensor(
    cat,
    (Edge("bl", bond_left), Edge("pb", phys_space)),
    (Edge("pt", phys_space), Edge("br", bond_right)),
  )
  return tensor

class mkXXX:
  su2 = SU2()
  phys = su2.space({1: 1})
  trivial = su2.space({0: 1})
  bond = su2.space({0: 2, 2: 1})

  @classmethod
  def left(cls) -> SymmetricTensor:
    t = construct_empty_mpo(SU2(), cls.phys, cls.trivial, cls.bond)
    t.set_block((0,1,1,0),(1,),np.array([[[[1.0, 0.0]]]], dtype=complex))
    t.set_block((0,1,1,2),(1,),np.array([[[[1.0]]]], dtype=complex))
    return t

  @classmethod
  def W(cls, J:float=1.0) -> SymmetricTensor:
    t = construct_empty_mpo(cls.su2, cls.phys, cls.bond, cls.bond)
    t.set_block((0, 1, 1, 0), (1,), np.array([[[[1.0, 0.0]]], [[[0.0, 1.0]]]], dtype=complex))
    t.set_block((0, 1, 1, 2), (1,), np.array([[[[1.0]]], [[[0.0]]]], dtype=complex))
    t.set_block((2, 1, 1, 0), (1,), np.array([[[[0.0, J * -0.75]]]], dtype=complex))
    return t

  @classmethod
  def right(cls, J:float=1.0) -> SymmetricTensor:
    c = J * -0.75
    t = construct_empty_mpo(cls.su2, cls.phys, cls.bond, cls.trivial)
    t.set_block((0, 1, 1, 0), (1,), np.array([[[[0.0]]], [[[1.0]]]], dtype=complex))
    t.set_block((2, 1, 1, 0), (1,), np.array([[[[c]]]], dtype=complex))
    return t

  @classmethod
  def chain(cls, n_sites:int, J:float=1.0) -> list[SymmetricTensor]:
    return [cls.left()] + [cls.W(J) for _ in range(n_sites -2)] + [cls.right(J)]

class mkGoldenChain:
  fib = Fib()
  phi = (1.0 + np.sqrt(5.0)) / 2.0
  phi2 = -phi ** -2
  phi1 = -phi ** -1
  phys = fib.space({Fib.TAU: 1})
  trivial = fib.space({Fib.VAC: 1})
  bond = fib.space({Fib.VAC: 2, Fib.TAU: 1})

  @classmethod
  def left(cls) -> SymmetricTensor:
    t = construct_empty_mpo(cls.fib, cls.phys, cls.trivial, cls.bond)
    t.set_block((Fib.VAC, Fib.TAU, Fib.TAU, Fib.VAC), (Fib.TAU,), np.array([[[[1.0, 0.0]]]]))
    t.set_block((Fib.VAC, Fib.TAU, Fib.TAU, Fib.TAU), (Fib.TAU,), np.array([[[[1.0]]]]))
    return t

  @classmethod
  def W(cls) -> SymmetricTensor:
    t = construct_empty_mpo(cls.fib, cls.phys, cls.bond, cls.bond)
    t.set_block((Fib.VAC, Fib.TAU, Fib.TAU, Fib.VAC), (Fib.TAU,), np.array([[[[1.0, cls.phi2]]], [[[0.0, 1.0]]]]))
    t.set_block((Fib.VAC, Fib.TAU, Fib.TAU, Fib.TAU), (Fib.TAU,), np.array([[[[1.0]]], [[[0.0]]]]))
    t.set_block((Fib.TAU, Fib.TAU, Fib.TAU, Fib.VAC), (Fib.TAU,), np.array([[[[0.0, cls.phi1]]]]))
    return t

  @classmethod
  def right(cls) -> SymmetricTensor:
    t = construct_empty_mpo(cls.fib, cls.phys, cls.bond, cls.trivial)
    t.set_block((Fib.VAC, Fib.TAU, Fib.TAU, Fib.VAC), (Fib.TAU,), np.array([[[[cls.phi2]]], [[[1.0]]]]))
    t.set_block((Fib.TAU, Fib.TAU, Fib.TAU, Fib.VAC), (Fib.TAU,), np.array([[[[cls.phi1]]]]))
    return t

  @classmethod
  def chain(cls, n_sites:int) -> list[SymmetricTensor]: # TODO: extra params in golden chain paper
    assert n_sites >= 2
    return [cls.left()] + [cls.W() for _ in range(n_sites - 2)] + [cls.right()]

if __name__ == "__main__":
  L, R = mkXXX.left(), mkXXX.right()
  two_site = L.contract(R, [L.codomain[1]], [R.domain[0]], prefix_other="r:")
  bm = next(e for e in two_site.fusion_tree.internal_edges if e.id == L.codomain[1].id)
  two_site.fmove(bm)

  print(two_site)

  ref = xxx_two_sites(J=1.0)

  for s in (0, 2):
    assert np.isclose(two_site.block((0,1, 1, 1, 1,0), (1,s,1)).item(), ref.block((1, 1, 1, 1), (s,)).item())

  from symmnet.categories import Fib

  L, R = mkGoldenChain.left(), mkGoldenChain.right()

  two_site = L.contract(R, [L.codomain[1]], [R.domain[0]], prefix_other="r:")
  bm = next(e for e in two_site.fusion_tree.internal_edges if e.id == L.codomain[1].id)
  two_site.fmove(bm)

  print(two_site)

  ref = construct_golden_chain_two_sites()

  for s in (Fib.VAC, Fib.TAU):
    assert np.isclose(
      two_site.block((Fib.VAC, Fib.TAU, Fib.TAU, Fib.TAU, Fib.TAU, Fib.VAC), (Fib.TAU, s, Fib.TAU)).item(),
      ref.block((Fib.TAU, Fib.TAU, Fib.TAU, Fib.TAU), (s,)).item(),
    )