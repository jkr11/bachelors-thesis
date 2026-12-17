from functools import lru_cache
import numpy as np
from sympy.physics.wigner import clebsch_gordan
from sympy import Rational
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

sector = Any

class Symmetry(ABC):
  @abstractmethod
  def unit(self) -> sector:
    ...

  @classmethod
  @abstractmethod
  def possible_charge_sectors(cls, a: sector, b: sector) -> Sequence[sector]:
    pass

  @abstractmethod
  def R_symbol(self, a: sector, b: sector, c: sector) -> sector: ...

  @abstractmethod
  def F_symbol(self, a, b, c, d, e, f) -> sector: ...

  @classmethod
  def is_valid(cls, a, b, c):
    return c in cls.possible_charge_sectors(a, b)

  @abstractmethod
  def dimension(self, a) -> float: ...

  # Make this such as we have fibered and non-fiber-functored symmetries
  def basis_values(self, a: sector) -> Sequence[Any]:
    dimension = self.dimension(a)
    if not float(dimension).is_integer():
      raise NotImplementedError(f"Irrep {a!r} has non-integer dimension {dimension}")
    return tuple(range(int(dimension)))

  def structural_tensor(self, a, b, c, ma, mb, mc) -> Any:
    raise NotImplementedError(f"{type(self).__name__} has no dense structural tensors")



class Z2(Symmetry):
  def unit(self):
    pass

  @classmethod
  def possible_charge_sectors(cls, a: sector, b: sector) -> list[sector]:
    return [(a + b) % 2]

  def R_symbol(self, a: int, b: int, c: int) -> int:
    return 1


class sVect(Z2):
  def R_symbol(self, a, b, c) -> sector:
    return (-1) ^ (a * b)


class U1(Symmetry):
  def unit(self):
    return 0

  def dimension(self, a) -> float:
    return 1.0

  @classmethod
  def possible_charge_sectors(cls, a: float, b: float) -> list[float]:
    return [a + b]

  def R_symbol(self, a: int, b: int, c: int) -> int:
    return (-1) ** (a * b)

  def F_symbol(self, a, b, c, d, e, f) -> Any:
    return 1

  @classmethod
  def structural_tensor(cls, a, b, c, ma, mb, mc):
    return 1.0 if a + b == c else 0.0


class SU2(Symmetry):
  # TODO: tjhis has been changes to 2*x so we only have ints
  def unit(self):
    return 0

  @classmethod
  def possible_charge_sectors(cls, a: int, b: int) -> list[int]:
    return list(np.arange(abs(a - b), a + b + 1, 1))
    #return list()

  @classmethod
  @lru_cache(maxsize=1024)
  def structural_tensor(cls, a, b, c, ma, mb, mc):
    def exact(x):
      return Rational(round(2 * float(x)), 2)

    return float(clebsch_gordan(*(exact(x) for x in (a, b, c, ma, mb, mc))))

  def basis_values(self, a: float) -> Sequence[float]:
    return tuple(-a + i for i in range(int(round(2 * a)) + 1))

  def R_symbol(self, a, b, c):
    return (-1) ** (a + b - c)

  def F_symbol(self, a, b, c, d, e, f) -> Any:
    raise NotImplementedError

  def dimension(self, a: float) -> float:
    return 2 * a + 1


class SU2_3(Symmetry):
  def unit(self): ...

  @classmethod
  def possible_charge_sectors(self, a: float, b: float) -> list[float]:
    return list(np.arange(abs(a - b), min(a + b, 3.0 - a + b) + 0.1, 1.0))


# TODO: rename to '1' and 'tau'? or '1' and 't'?
class Fib(Symmetry):
  def unit(self):
    return 0.0

  @classmethod
  def possible_charge_sectors(cls, a: float, b: float) -> list[float]:
    if a == 0.0:
      return [b]
    if b == 0.0:
      return [a]
    if a == 1.0 and b == 1.0:
      return [0.0, 1.0]
    return []

  def R_symbol(self, a, b, c) -> float:
    if a == 1.0 and b == 1.0:
      if c == 0.0:
        return np.exp(-4j * np.pi / 5)
      if c == 1.0:
        return np.exp(3j * np.pi / 5)
    return 1.0

  def F_symbol(self, a, b, c, d, e, f) -> float:
    phi = (1 + np.sqrt(5)) / 2
    if a == b == c == d == 1.0:
      if e == 0.0 and f == 0.0:
        return 1 / phi
      if e == 0.0 and f == 1.0:
        return 1 / np.sqrt(phi)
      if e == 1.0 and f == 0.0:
        return 1 / np.sqrt(phi)
      if e == 1.0 and f == 1.0:
        return -1 / phi

    return 1.0

  def dimension(self, a) -> float:
    import math
    if a == 0.0: return 1.0
    elif a == 1.0: return (1 + math.sqrt(5))/2

# class ProductSymmetry(Symmetry):
# def __init__(cls, sym1: Symmetry, sym2: Symmetry):
#   cls.sym1 = sym1
#   cls.sym2 = sym2

# @classmethod
# def possible_charge_sectors(cls, a, b):
#   outcomes1 = cls.sym1.possible_charge_sectors(a[0], b[0])
#   outcomes2 = cls.sym2.possible_charge_sectors(a[1], b[1])
#   return [(j, q) for j in outcomes1 for q in outcomes2]

# @classmethod
# @staticmethod
# def structural_tensor(cls, a, b, c, ma, mb, mc):
#   pass

# # def R_symbol(self, a,b,c):
# #  return self.sym1.R_symbol(a[0],b[0],c[0]) * self.sym2.R_symbol(a[1],b[1],c[1])
# print(SU2.possible_charge_sectors(1.5, 0.5))

# electroweak_sym = ProductSymmetry(SU2(), U1())


# particle_a = (0.5, -1)
# particle_b = (0.5, 1)

# allowed = electroweak_sym.possible_charge_sectors(particle_a, particle_b)

# print(allowed)
