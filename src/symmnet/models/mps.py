from symmnet.tensor_v2 import SymmetricTensor, Edge
from symmnet.categories import Fib, SU2, U1, Z2, unit_space, FusionCategory, Space

# Builds the full mpos with left and right bonds 0. Needs a phys_site since this may be arbitrary.
def build_full_mps(cat:FusionCategory, n_sites:int, phys_site:Space, fill:str="random") -> list[SymmetricTensor]:
  n = n_sites // 2
  cur = unit_space(cat)
  spaces = [cur] + [cur := cur * phys_site for _ in range(n)]
  spaces += spaces[::-1] if n_sites % 2 else spaces[-2::-1]

  bonds = [Edge("b0", cur)] + [Edge(f"b{i}", cur := cur * phys_site) for i in range(1, n + 1)]
  bonds += [Edge(f"b{i}", edge.space) for i, edge in enumerate(bonds[-2::-1], start=n + 1)]
  tensors = []
  for i in range(n_sites):
    tensors.append(SymmetricTensor(
      cat,
      domain=(Edge(f"bl{i}", spaces[i]), Edge(f"p{i}", phys_site)),
      codomain=(Edge(f"br{i}", spaces[i+1]),),
      fill=fill
    ))
  return tensors

def singlet_chain_mps(n_sites: int, cat=None):
  if n_sites % 2:
    raise ValueError("singlet chain needs even #sites")
  cat = cat or SU2()
  phys, singlet, half = cat.space([1]), cat.space([0]), cat.space([1])
  return [
    SymmetricTensor(cat, [singlet if i % 2 == 0 else half, phys], [half if i % 2 == 0 else singlet], fill="ones")
    for i in range(n_sites)
  ]

def vdot(Alist:list[SymmetricTensor], Blist:list[SymmetricTensor]) -> float:
  ...

if __name__ == "__main__":
  print(build_full_mps(Fib(), 8, Fib().space({Fib.TAU:1}))) # Waste of params?
