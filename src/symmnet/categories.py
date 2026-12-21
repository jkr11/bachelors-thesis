from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Hashable, Sequence, Mapping
from functools import lru_cache
from enum import Enum, auto
from typing import Any
from dataclasses import dataclass
import math
import numpy as np


class BraidingType(Enum):
  NONE = auto()  # No braiding allowed
  BOS = auto()  # Braiding is trivially always one
  SYMM = auto()  # symmetric fusion category
  ANY = auto()  # Anyonic braiding, nonsymmetric --> Is thsi affected by the S-matrix?


class FusionCategory[S: Hashable](ABC):
  braiding_type: BraidingType = BraidingType.ANY

  @abstractmethod
  def unit(self) -> S: ...
  @abstractmethod
  def dual(self, a:S) -> S: ...
  @abstractmethod
  def fusion_outcomes(self, a:S, b:S) -> Sequence[S]: ...  # Change to a dict because of multiplicites
  @abstractmethod
  def N(self, a:S, b:S, c:S) -> int: ...
  @abstractmethod
  def F(self, a, b, c, d, e, f) -> np.ndarray: ...

  def R(self, a:S, b:S, c:S, inv:bool=False) -> np.ndarray:  # This is not abstract cause some may not implement it? but we can drop the None sector
    raise NotImplementedError(f"{type(self).__name__} is not braided with type {self.braiding_type}")

  def Z(self, a:S) -> np.ndarray:
    """The Z-isomorphism as given in tensorkit / lasyten (add this to the thesis ifnally)"""
    raise NotImplementedError(f"{type(self).__name__} does not define a Z-isomorphism.")

  def irreps(self) -> Sequence[S]:
    raise NotImplementedError(f"Irr({type(self).__name__}) is not finite.")

  def label(self, a:S) -> str:
    return str(a)

  # --- derived methods
  def is_valid(self, a:S, b:S, c:S) -> bool:
    return self.N(a, b, c) > 0

  # Again we should override this for performance reasons. However F-moves will be cached anyways?
  def dim(self, a:S) -> float:
    u = self.unit()
    return 1.0 / abs(self.F(a, self.dual(a), a, a, u, u)[0, 0, 0, 0])

  def twist(self, a:S) -> complex:  # We dont even need this one i think but we can make some theoretical computations
    return sum(self.dim(c) * np.trace(self.R(a, a, c)) for c in self.fusion_outcomes(a, a)) / self.dim(a)

  def bend_factor(self, par, sib): # TODO: fixthis finally
    return math.sqrt(self.dim(par) / self.dim(sib))

  # Builds a space from cat.Space() so we do not always have to pass cat() to the Space constructor
  def space(self, sectors:Mapping[S,int]|list[S]) -> Space:
    degeneracies = sectors if isinstance(sectors, Mapping) else dict.fromkeys(sectors, 1) # TODO whty not check
    return Space(self, dict(degeneracies))

  # ---- eq stuff
  def __eq__(self, other) -> bool: return type(self) is type(other)
  def __hash__(self): return hash(type(self))

class MultiplicityFreeFusionCategory[S: Hashable](FusionCategory[S]):
  def N(self, a, b, c) -> int:
    return int(c in self.fusion_outcomes(a, b))

  def F(
    self, a, b, c, d, e, f
  ) -> complex: ...  # Overriding this is illegal, what to do? Probaly return an array still but then what? Will we do multiplicities anyhow?

# we dont need to inherit when using generics as long as this somehow gets dim? then it would be a mixin?
class FibreFunctor[S: Hashable](FusionCategory[S]):
  """Categories that can be evaluated to a dense tensor, see discussion in [chapter i havent written]"""

  def basis_values(self, a: S) -> Sequence[Any]:
    d = self.dim(a)
    if not float(d).is_integer():
      raise NotImplementedError(f"Fiber functors need integer dimensions on the legs, but was {d}.")
    else:
      return range(int(d))

  @abstractmethod  # What to type ma mb mc as? we have access cause it is a fiber functor but what are these for example for SU(3)? are they just 1 if we dont?
  def structural_tensor(self, a: S, b: S, c: S, ma, mb, mc) -> float: ...


@dataclass(frozen=True, slots=True)
class ProductSector[S: Hashable, T: Hashable]:
  left: S
  right: T

  def __repr__(self) -> str: return f"({self.left} ⊠ {self.right})"


class DeligneProductCategory[S: Hashable, T: Hashable](FusionCategory[ProductSector[S, T]]):
  def __init__(self, left:FusionCategory[S], right:FusionCategory[T]):
    self.left = left
    self.right = right
    # TODO : determine braiding type
    self.braiding_type = BraidingType.ANY

  def unit(self) -> ProductSector[S, T]:
    return ProductSector(self.left.unit(), self.right.unit())

  def dual(self, a: ProductSector[S, T]):
    return ProductSector[S, T](
      self.left.dual(a.left),
      self.right.dual(a.right),
    )

  def fusion_outcomes(self, a: ProductSector[S, T], b: ProductSector[S, T]) -> Sequence[ProductSector[S, T]]:
    return tuple(ProductSector(l, r) for l in self.left.fusion_outcomes(a.left, b.left) for r in self.right.fusion_outcomes(a.right, b.right))

  def N(self, a: ProductSector[S, T], b: ProductSector[S, T], c: ProductSector[S, T]) -> int:
    return self.left.N(a.left, b.left, c.left) * self.right.N(a.right, b.right, c.right)

  def F(self, a, b, c, d, e, f):
    return np.einsum(
      "ijkl,mnop->imjnkolp",
      self.left.F(a.left, b.left, c.left, d.left, e.left, f.left), 
      self.F(a.right, b.right, c.right, d.right, e.right, f.right)
    )


class VecZN(MultiplicityFreeFusionCategory[int]):
  braiding_type = BraidingType.BOS

  def __init__(self, n: int, p: int):
    self.n, self.p = n, p % n
    if self.p != 0:
      self.braiding_type = BraidingType.NONE

  def unit(self) -> int: return 0
  # VecZN is a abelian rep and thus all of them are 1-dim. TODO: mixin for this?
  def dim(self, a: int) -> int: return 1
  def dual(self, a: int) -> int: return (-a) % self.n

  def irreps(self) -> Sequence[int]: return range(self.n)

  def fusion_outcomes(self, a: int, b: int) -> Sequence[int]:
    return [(a + b) % self.n]

  # anomalous groups like graded ZN require 3-cocyles as the solutions ot the pentagons.
  def F(self, a, b, c, d, e, f) -> complex:
    if self.p == 0:
      return 1.0
    return np.exp(2j * np.pi * self.p * a * (b + c - (b + c) % self.n) / self.n**2)


class ZN(FibreFunctor[int], VecZN):  # Is this just inefficient for instantiations of F?
  def __init__(self, n: int):
    super().__init__(n, 0)

  def basis_values(self, a: int): return (1,)  # ??? TODO is thsi correct

  def structural_tensor(self, a, b, c, ma, mb, mc) -> float:
    return 1.0 if (a + b) % self.n == c else 0.0


class Z2(ZN): # This is probably not efficient either
  def __init__(self):
    super().__init__(2)


class sVect(Z2):  # Is this not also an anomalous Z-n instance?
  braiding_type = BraidingType.ANY

  def R(self, a, b, c=None) -> complex: return (-1) ** (a * b)


class U1(FibreFunctor, MultiplicityFreeFusionCategory):
  braiding_type = BraidingType.BOS

  def unit(self): return 0
  def dim(self, a): return 1.0
  def dual(self, a): return -a
  def fusion_outcomes(self, a, b): return [a + b]

  def F(self, a, b, c, d, e, f): return 1.0

  def structural_tensor(self, a, b, c, ma, mb, mc) -> float:
    return 1.0 if a + b == c else 0.0


class FibS(Enum):
  VAC = 0
  TAU = 1

  def __str__(self) -> str: return "𝜏" if self.value == 1 else "I"


class Fib(MultiplicityFreeFusionCategory):
  VAC, TAU = FibS.VAC, FibS.TAU
  phi = (1 + math.sqrt(5)) / 2
  _Fmat = np.array([[1 / phi, phi**-0.5], [phi**-0.5, -1 / phi]])
  _Findex = {FibS.VAC: 0, FibS.TAU: 1}
  _Rvals = {
    (FibS.TAU, FibS.TAU, FibS.VAC): np.exp(-4j * np.pi / 5),
    (FibS.TAU, FibS.TAU, FibS.TAU): np.exp(3j * np.pi / 5),
  }

  def unit(self): return self.VAC
  def dual(self, a): return a
  def irreps(self): return (self.VAC, self.TAU)
  def dim(self, a): return self.phi if a == self.TAU else 1.0

  def fusion_outcomes(self, a, b):
    if a == self.VAC:
      return [b]
    if b == self.VAC:
      return [a]
    return [self.VAC, self.TAU]

  def F(self, a, b, c, d, e, f):
    if not (self.N(a, b, e) and self.N(e, c, d) and self.N(b, c, f) and self.N(a, f, d)):
      return 0.0
    if a == b == c == d == self.TAU:
      return self._Fmat[self._Findex[e], self._Findex[f]]
    return 1.0

  def R(self, a, b, c, inv: bool = False):
    if not self.N(a, b, c):
      return 0.0
    r = self._Rvals.get((a, b, c), 1.0)
    return np.conjugate(r) if inv else r

# TODO: outsource calcs such as these here
from sympy import Rational
from sympy.physics.wigner import wigner_6j
import math


@lru_cache(maxsize=None)
def _six_j(a, b, e, c, d, f) -> float:
  def h(x):
    return Rational(x, 2)
  #print("6j called with:", (h(a), h(b), h(e), h(c), h(d), h(f)))
  return float(wigner_6j(h(a), h(b), h(e), h(c), h(d), h(f)))


class SU2(MultiplicityFreeFusionCategory[int]):  # We implement this as 2j for clarity
  def __init__(self):
    self.fusion_calls = 0

  def unit(self):
    return 0

  def dim(self, a: int) -> int:
    return a + 1

  def dual(self, a: int) -> int:
    return a

  def fusion_outcomes(self, a, b):
    self.fusion_calls += 1  # Do not like this
    return range(abs(a - b), a + b + 1, 2)

  def F(self, a, b, c, d, e, f):
    phase = (-1) ** ((a + b + c + d) // 2)
    return phase * math.sqrt((e + 1) * (f + 1)) * _six_j(a, b, e, c, d, f)

  def recouple(self, x1, x2, y1, y2, c, g, channel="left"):
    return (-1) ** ((x2 + y1 + c + g) // 2) * math.sqrt((c + 1) * (g + 1)) * _six_j(x1, x2, c, y2, y1, g)

  def R(self, a, b, c):  # Also the array issue
    return (-1) ** ((a + b - c) // 2)  # Int division does not yet work this out

  def frob_schur(self, a):
    return (-1) ** a

  def label(self, a: int) -> str:
    from fractions import Fraction

    return str(Fraction(a, 2))

  def Z(self, a: int) -> np.ndarray:
    z = np.zeros((a + 1, a + 1), dtype=int)
    for i in range(a + 1):
      z[i, a - i] = (-1) ** (a - i)
    return z

# See also: grothendieck.py for the inital sketch of this. Not sure if this is optimal though.
class Space[Sector]:
  """
  This is the expression that arises after reducing an object in a FusionCategory, i.e. we always store V = \bigoplus_a m_a * V_a for the space.
  """

  def __init__(self, category: FusionCategory|MultiplicityFreeFusionCategory, multiplicities: Mapping[Sector, int]):
    self.cat = category
    self.multiplicities = multiplicities

  def __repr__(self) -> str:
    sectors = " + ".join(f"{multiplicity}{sector}" for sector, multiplicity in self.multiplicities.items())

    return f"Space({self.cat.__class__.__name__}, {{{sectors}}})"

  def __str__(self) -> str:
    return " + ".join(
      f"{multiplicity}·{self.cat.label(sector)}" if multiplicity != 1 else f"{self.cat.label(sector)}"
      for sector, multiplicity in self.multiplicities.items()
    )

  @property
  def sectors(self) -> tuple[Sector, ...]:
    return tuple(sector for sector, multiplicity in self.multiplicities.items() if multiplicity > 0)

  def dual(self) -> Space:
    return Space(self.cat, {self.cat.dual(sect): mul for sect, mul in self.multiplicities.items()})

  def degeneracy(self, sector: Sector) -> int:
    return self.multiplicities.get(sector, 0)

  def dim(self) -> float:
    return sum(self.degeneracy(sector) * self.cat.dim(sector) for sector in self.sectors)

  def __add__(self, other: Space[Sector]) -> Space[Sector]:
    assert self.cat == other.cat
    smul = dict(self.multiplicities).copy()
    for sector, mult in other.multiplicities.items():
      smul[sector] = smul.get(sector, 0) + mult
    return Space(self.cat, smul)

  def __mul__(self, other: Space[Sector]) -> Space[Sector]:
    assert self.cat == other.cat, "Cats were notequal"
    smul = dict(self.multiplicities).copy()
    omul = dict(other.multiplicities).copy()
    mul = {}
    for secta, multa in smul.items():
      for secto, multo in omul.items():
        for sectr in self.cat.fusion_outcomes(secta, secto):
          mul[sectr] = mul.get(sectr, 0) + multa * multo
    return Space(self.cat, mul)

  def __eq__(self, other: object) -> bool:
    if not isinstance(other, Space):
      return NotImplemented
    return all(
      self.cat == other.cat and
      self.degeneracy(sector) == other.degeneracy(sector) for sector in set(self.multiplicities) | set(other.multiplicities)
    )

  def __hash__(self):
    return hash(frozenset(
      (sector, self.degeneracy(sector))
      for sector in self.sectors
    ))


def unit_space(cat: MultiplicityFreeFusionCategory) -> Space:  # TODO: check
  return Space(cat, {cat.unit(): 1})


doubled_fib = DeligneProductCategory(Fib(), Fib())

if __name__ == "__main__":
  fib = Fib()
  space = Space(fib, {fib.VAC: 1, fib.TAU: 2})
  space2 = Space(fib, {fib.TAU: 2})
  print(space * space2)
  print(space.dual())
  one = ProductSector(Fib.VAC, Fib.VAC)
  tau_both = ProductSector(Fib.TAU, Fib.TAU)
  print(Fib().irreps())
  print(doubled_fib.fusion_outcomes(tau_both, tau_both))
