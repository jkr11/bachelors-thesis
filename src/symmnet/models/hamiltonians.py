from symmnet.categories import SU2, Fib, FusionCategory, Space, unit_space
from symmnet.tensor_v2 import SymmetricTensor
from symmnet.fusiontree_v2 import Edge

import numpy as np

def fib_two_site_tensor(a:complex, b:complex) -> SymmetricTensor:
  fib = Fib()
  tau = Fib.TAU
  V = fib.space(sectors = {tau:1})
  tensor = SymmetricTensor(fib, [V,V],[V,V], fill="zeros", dtype=float)
  print(tensor)
  tensor.set_block((tau,tau,tau,tau),(Fib.VAC,), np.array(a).reshape((1,1,1,1)))
  tensor.set_block((tau,tau,tau,tau),(tau,), np.array(b).reshape((1,1,1,1)))
  print(tensor)
  return tensor

def construct_golden_chain_two_sites():
  return fib_two_site_tensor(-1.0, 0)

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


if __name__== "__main__":
  construct_golden_chain_two_sites()