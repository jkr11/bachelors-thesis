from symmnet.tensor_v2 import SymmetricTensor, Edge
from symmnet.categories import Fib, SU2, U1, Z2, unit_space, FusionCategory, Space

def build_full_mps(cat:FusionCategory, n_sites:int, phys_site:Space, fill:str="random") -> list[SymmetricTensor]:
  n = n_sites // 2
  phys = phys_site
  phys_edges = [Edge(f"ph{i}", phys) for i in range(n_sites)]
  cur = unit_space(cat)
  bonds = [Edge("b0", cur)] + [Edge(f"b{i}", cur := cur * phys) for i in range(1, n + 1)]
  bonds += [Edge(f"b{i}", edge.space) for i, edge in enumerate(bonds[-2::-1], start=n + 1)]
  tensors = []
  for i in range(len(phys_edges) - 1):
    tensors.append(SymmetricTensor(
      cat,domain=(bonds[i],),
      codomain=(phys_edges[i],bonds[i + 1]),
      fill="random"
      ))
    print(tensors[-1])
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
