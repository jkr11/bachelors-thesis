from __future__ import annotations

from collections.abc import Mapping, Sequence, Hashable
from math import prod

import numpy as np

from symmnet.fusiontree_v2 import Edge, FusionTree, NodeType, left_aligned_tree, Space
from symmnet.categories import FusionCategory

type Sector = Hashable

ChargeKey = frozenset[tuple[Edge, Sector]]
# fmt : off


def charge_key(assignment: Mapping[Edge, Sector]) -> ChargeKey:
  return frozenset(assignment.items())  # Why cant this language be normal -> This must mean this is bad code

def _maybe_edge(x:Space|Edge, name:str) -> Edge:
  if isinstance(x, Edge): return x
  elif isinstance(x, Space): return Edge(name, x)

class SymmetricTensor: # Make inherit from abcTensor???T OTO
  """Symmetric tensor with degeneracy axes ordered as domain + codomain. TODO: lasyten uses codomain[::-1] here? what do we do?"""

  def __init__(
    self,
    cat:FusionCategory,
    domain:Sequence[Space | Edge],
    codomain:Sequence[Space | Edge],
    fill:str="zeros",
    blocks:Mapping[ChargeKey, np.ndarray]|None=None,
    *, 
    dtype=complex,
  ) -> None:
    self.fusion_tree = FusionTree.default(
      cat,
      tuple([_maybe_edge(s, f"d{i}") for i, s in enumerate(domain)]),
      tuple([_maybe_edge(s, f"c{i}") for i, s in enumerate(codomain)])
    )
    self.degeneracy_tensors = {}
    if blocks is not None:
      self.degeneracy_tensors = blocks
    else:
      self.fill_random_degeneracy_tensors(fill, dtype=dtype) # TODO: make ret
    self._validate()


  @classmethod
  def from_tree(cls, fusiontree:FusionTree, fill:str="random", blocks:Mapping[ChargeKey, np.ndarray]|None=None) -> SymmetricTensor:
    self = cls.__new__(cls) # TODO is this really how you do it?
    self.fusion_tree = fusiontree
    if blocks is not None:
      self.degeneracy_tensors = blocks
    else:
      self.fill_random_degeneracy_tensors(fill)
    return self

  #@classmethod # TODO: split from_tree
  #def from_blocks(cls, blocks:Mapping[ChargeKey, np.ndarray]) -> SymmetricTensor:

  def _validate(self):
    ndim = len(self.fusion_tree.boundary)
    for assignment in self.fusion_tree.charge_assignments():
      deg = self.degeneracy_tensors[charge_key(assignment)]
      assert ndim == deg.ndim, "degenracy tensor must have same shape as full"
    tree = self.fusion_tree
    for a in tree.charge_assignments():
      key = charge_key(a)
      if key not in self.degeneracy_tensors:
        raise ValueError(f"missing block for {[(e.id, s) for e, s in a.items()]}")
      expected = tuple(e.degeneracy(a[e]) for e in tree.boundary)
      got = self.degeneracy_tensors[key].shape
      if got != expected:
        raise ValueError(f"block {[(e.id, a[e]) for e in tree.boundary]} has shape {got}, but the spaces require {expected}")

  @property
  def shape(self) -> tuple[float, ...]:
    assignments = self.fusion_tree.charge_assignments()
    dimensions = []
    for axis, edge in enumerate(self.fusion_tree.boundary):
      sector_dimensions = {}
      for assignment in assignments:
        key = charge_key(assignment)
        sector = assignment[edge]
        sector_dimensions.setdefault(
          sector,
          self.fusion_tree.category.dim(sector) * self.degeneracy_tensors[key].shape[axis],
        )
      dimensions.append(sum(sector_dimensions.values()))
    return tuple(dimensions)

  @property
  def dim(self) -> float: return prod(self.shape)
  @property
  def ndim(self) -> int: return len(self.fusion_tree.boundary)
  @property
  def domain(self): return self.fusion_tree.domain
  @property
  def codomain(self): return self.fusion_tree.codomain
  @property
  def signature(self): return f"{self._domain_str} -> {self._codomain_str}"
  @property
  def _domain_str(self) -> str: return " ⊗ ".join(f"({str(edge.space)})" for edge in self.fusion_tree.domain) or "I"
  @property
  def _codomain_str(self) -> str: return " ⊗ ".join(f"({str(edge.space)})" for edge in self.fusion_tree.codomain) or "I"

  def __str__(self) -> str:
    MAX_BLOCKS = 6
    threshold = 20
    edgeitems = 2
    precision = 3
    values = True
    tree = self.fusion_tree
    cat = tree.category
    _domain = self._domain_str
    _codomain = self._codomain_str
    lines = [f"Tensor{self.fusion_tree.category} with charges", f"  {_domain} -> {_codomain}"]
    assignments = tree.charge_assignments()
    shown = assignments if MAX_BLOCKS is None else assignments[:MAX_BLOCKS]
    with np.printoptions(threshold=threshold, edgeitems=edgeitems, precision=precision, suppress=True):
      for assignment in shown:
        block = self.degeneracy_tensors[charge_key(assignment)]
        if isinstance(block, int):
          block = np.array([block])
        outer = ", ".join(str(cat.label(assignment[e])) for e in tree.boundary)
        internal = ", ".join(str(cat.label(assignment[e])) for e in tree.internal_edges)
        head = f"  outer=({outer}), internal=({internal}), shape={block.shape}"
        if values:
          head += f", value={np.array2string(block, prefix='  ')}"
        lines.append(head)

    if len(shown) < len(assignments):
      lines.append(f"  ... {len(assignments) - len(shown)} more blocks")
    return "\n".join(lines)


  def fill_random_degeneracy_tensors(self, type:Literal["ones","zeros","random"], dtype=complex):
    rng = np.random.default_rng(seed=13371337)
    assigns = self.fusion_tree.charge_assignments()

    data = {}
    for aa in assigns:
      shape = tuple(edge.degeneracy(aa[edge]) for edge in self.fusion_tree.boundary)
      if type=="zeros":
        r_block = np.zeros(shape)
      elif type=="ones":
        r_block = np.ones(shape)
      else:
        r_block = rng.standard_normal(shape)
      data[charge_key(aa)] = r_block
    self.degeneracy_tensors = data

  def fmove(self, edge: Edge) -> None:
    print(f"Using fmove on edge: {edge}")
    old_assignments = self.fusion_tree.charge_assignments()
    old_nodes = [node for node in self.fusion_tree.nodes if edge in node]
    node_a, node_b = old_nodes
    a, b = (item for item in node_a if item is not edge)
    c, d = (item for item in node_b if item is not edge)
    # We follow the paper here and list this carefully, however this would be a point for the block offset implementation if wanted. TODO
    old_data = {charge_key(assignment): self.degeneracy_tensors[charge_key(assignment)] for assignment in old_assignments}

    self.fusion_tree.fmove(edge)
    new_data = {}
    for new_assignment in self.fusion_tree.charge_assignments():
      terms = []
      for old_assignment in old_assignments:
        if any(old_assignment[other_edge] != new_assignment[other_edge] for other_edge in old_assignment if other_edge is not edge):
          continue
        # Here we do the transformation from [F^abc_d]_e^f
        weight = self.fusion_tree.category.F(
          old_assignment[a],
          old_assignment[b],
          old_assignment[c],
          old_assignment[d],
          old_assignment[edge],
          new_assignment[edge],
        )
        terms.append(weight * old_data[charge_key(old_assignment)])

      result = np.zeros_like(terms[0], dtype=complex) # TODO: dtype handling 
      for term in terms:
        result += term
      new_data[charge_key(new_assignment)] = result

    self.degeneracy_tensors = new_data

  def rmove(self, node_index: int, under: bool = False) -> None:
    assignments = self.fusion_tree.charge_assignments()
    node = self.fusion_tree.nodes[node_index]
    if self.fusion_tree.directions[node_index] == NodeType.fusion:
      a, b, c = node
    else:
      a, b, c = node[1], node[2], node[0]
    boundary = self.fusion_tree.boundary
    axes = (boundary.index(a), boundary.index(b)) if a in boundary and b in boundary else None

    self.fusion_tree.rmove(node_index)
    self.degeneracy_tensors = {
      charge_key(assignment): self.fusion_tree.category.R(
        assignment[a],
        assignment[b],
        assignment[c],
        under,  # TODO investigate
      )
      * (
        np.swapaxes(self.degeneracy_tensors[charge_key(assignment)], *axes)  # I hope this is right for axes, the programming guide does it for sure
        if axes is not None
        else self.degeneracy_tensors[charge_key(assignment)]
      )
      for assignment in assignments
    }

  # Well technically this is make siblings right?
  def _make_adjacent(self, edge1: Edge, edge2: Edge) -> None:
    if self.fusion_tree._legs_are_adjacent(edge1, edge2):
      return
    else:
      for e in self.fusion_tree.path_between_edges(edge1, edge2):
        self.fmove(e)
    assert self.fusion_tree._legs_are_adjacent(edge1, edge2)

  def _swap_adjacent_legs(self, edge1: Edge, edge2: Edge) -> None:
    # p#rint(f"Target: {edge1}, {edge2}")
    #for edge in self.fusion_tree.path_between_edges(edge1, edge2):
    #  self.fmove(edge)
    self._make_adjacent(edge1, edge2)
    # print(self.fusion_tree.nodes)
    node_index = next(i for i, node in enumerate(self.fusion_tree.nodes) if edge1 in node and edge2 in node)

    self.rmove(node_index)

  def permute(
    self,
    domain_order: Sequence[Edge] | None = None,
    codomain_order: Sequence[Edge] | None = None,
  ) -> None:  # TODO: function is stupid i think. But it gets absorbed into einsum anyways?
    for side, requested in (
      ("domain", domain_order),
      ("codomain", codomain_order),
    ):
      current = list(getattr(self.fusion_tree, side))
      target = current.copy() if requested is None else list(requested)

      # Yes bubble sort works since we practically never get more that 50 legs? I hope TODO: note for benchmarking
      for target_index, target_edge in enumerate(target):
        current_index = current.index(target_edge)
        while current_index > target_index:
          left, right = current[current_index - 1 : current_index + 1]
          # This should not require anymore F-moves at this point at the second instatiation
          self._swap_adjacent_legs(left, right)  # TODO: benchmark of this
          current[current_index - 1], current[current_index] = right, left
          current_index -= 1

  def fuse_legs(self, edge1: Edge, edge2: Edge) -> None:
    tree = self.fusion_tree
    ax1, ax2 = tree.axes(edge1, edge2)  # Need to do here because we remove the old ones
    print([deg.shape for deg in self.degeneracy_tensors.values()])

    old_charges = tree.charge_assignments()
    old_boundary = tree.boundary
    old = [(a, self.degeneracy_tensors[charge_key(a)]) for a in old_charges]
    fused, parent, vac = tree.fuse_legs(edge1, edge2)
    new_charge_sectors = tree.charge_assignments()
    E: dict[tuple, list[tuple]] = {}
    conts = {}

    for b in new_charge_sectors:
      out = tuple(b[e] for e in tree.boundary)
      ins = E.setdefault(out, [])
      idx = conts.setdefault(charge_key(b), [])
      for n, (a, _) in enumerate(old):
        # edges  exist before and after -> same sector
        if any(a[e] != b[e] for e in a if e in b):
          continue
        inp = tuple(a[e] for e in old_boundary)
        if inp not in ins:
          ins.append(inp)
        idx.append(n)

    for out, ins in E.items():
      print(out, ins)

    axis = min(ax1, ax2)

    # Step 4
    def fuse_axis(deg, ax: int):
      s = deg.shape
      return deg.reshape(s[:ax] + (s[ax] * s[ax + 1],) + s[ax + 2 :])

    merged = {}  # Dpmt save mew temsors just yet
    for a, deg in old:
      key = tuple(a[e] for e in old_boundary)
      merged[key] = fuse_axis(deg, axis)

    self.degeneracy_tensors.clear()

    for b in tree.charge_assignments():
      out = tuple(b[e] for e in tree.boundary)
      pieces = [merged[inp] for inp in sorted(E[out])]
      self.degeneracy_tensors[charge_key(b)] = np.concatenate(pieces, axis=axis)

    print([deg.shape for deg in self.degeneracy_tensors.values()])

  def bend_leg(self, leg: Edge, end: str = "right") -> Edge:
    tree, cat = self.fusion_tree, self.fusion_tree.category

    sname = "domain" if leg in tree.domain else "codomain"
    side = list(getattr(tree, sname))
    rest = [e for e in side if e is not leg]
    perm = rest + [leg] if end == "right" else [leg] + rest
    self.permute(**{f"{sname}_order": perm})
    oaxis = tree.axes(leg)[0]
    old = [(a, self.degeneracy_tensors[charge_key(a)]) for a in tree.charge_assignments()]

    oleg, nleg, sib, par = tree.reverse_extremal_leg(leg, end)
    naxis = tree.axes(nleg)[0]

    E = {}
    for a, block in old:
      aa = {e: s for e, s in a.items() if e is not leg}
      aa[nleg] = cat.dual(a[leg])

      factor = cat.bend_factor(a[par], a[sib])
      E[charge_key(aa)] = factor * np.moveaxis(block, oaxis, naxis)

    assert set(E) == {charge_key(a) for a in tree.charge_assignments()}
    self.degeneracy_tensors = E

  def remove_bubble(self) -> bool:
    tree =self.fusion_tree
    old = [(a, self.degeneracy_tensors[charge_key(a)]) for a in tree.charge_assignments()]
    res = tree.remove_bubble()

    if res is None:
      raise RuntimeError("Somethign failed when removing bubbles") # Just continue?
    x,y,p,q = res
    # p and q survive on their intersection due to schur
    self.degeneracy_tensors = {
      charge_key(b) : sum(
        block for a, block in old
        if a[p] == a[q] and all(a[e] == b[e] for e in b if e in a)
      )
      for b in tree.charge_assignments()
    }
    return True

  def fuse_to_operator(self):
    tree = self.fusion_tree
    while (d:= len(tree.domain)) > 1:
      self._make_adjacent(tree.domain[d-1], tree.domain[d-2])
      self.fuse_legs(tree.domain[d-1], tree.domain[d-2])
    assert len(tree.domain) == 1
    while (c:= len(tree.codomain)) > 1:
      self._make_adjacent(tree.codomain[d-1], tree.codomain[d-2])
      self.fuse_legs(tree.codomain[d-1], tree.codomain[d-2])
    assert len(tree.codomain) == 1

  def svd(self) -> tuple[SymmetricTensor, SymmetricTensor, SymmetricTensor]:
    assert len(self.fusion_tree.nodes) == 1
    UU, DD, VVt = {}, {}, {}
    for assignment in self.fusion_tree.charge_assignments():
      block = self.degeneracy_tensors[charge_key(assignment)]
      assert block.ndim == 2, f"Must be matrix for svd, was {block.ndim}"
      U, S, Vt = np.linalg.svd(block, full_matrices=False)
      UU[charge_key(assignment)] = U
      DD[charge_key(assignment)] = S
      VVt[charge_key(assignment)] = Vt

    # truncate nw
    #values = sorted(((s,c) for c, (_, S, _) in ))

    return (SymmetricTensor(self.fusion_tree, UU), SymmetricTensor(self.fusion_tree, DD), SymmetricTensor(self.fusion_tree, VVt))


def test_fmove_fib():
  print("Test F-move for Fib tensor")
  from symmnet.categories import Fib

  V = Space(
    category=Fib(),
    multiplicities={
      Fib.TAU: 1,
    },
  )
  j1, j2, j3, j4 = (Edge(f"e{i}", V) for i in range(4))
  j12 = Edge(12, None)
  tree = FusionTree(
    category=Fib(),
    domain=(j1, j2, j3),
    codomain=(j4,),
    nodes=(
      (j1, j2, j12),
      (j12, j3, j4),
    ),
    directions=(NodeType.fusion, NodeType.fusion),
  )
  degeneracy_tensors = {
    charge_key(assignment): np.full(
      (1, 1, 1, 1),
      0.0 if assignment[j12] == Fib.VAC else 1.0,
      dtype=complex,
    )
    for assignment in tree.charge_assignments()
  }
  tensor = SymmetricTensor(
    tree,
    degeneracy_tensors=degeneracy_tensors,
  )
  print(tensor)
  # tensor.fmove(j12)
  tensor.rmove(1, under=True)
  tensor.rmove(1, under=False)
  # Are self inverse, yes, need to do allclose for this. In fact implement allclose for these tensors no?
  print(tensor)
  print(tensor.dim)


def test_random_paper_things():
  from symmnet.categories import Fib, SU2

  V = Space(
    category=Fib(),
    multiplicities={
      Fib.TAU: 1,
    },
  )
  tensor = SymmetricTensor(fusion_tree=left_aligned_tree(Fib(), 5, V), degeneracy_tensors="ones")
  # print(tensor.domain)
  print(tensor.fusion_tree.nodes)
  domain = tensor.fusion_tree.domain
  tensor.permute(domain_order=(domain[1], domain[0], domain[2]))
  print(tensor)

  e1 = Edge("e1", Space(SU2(), {0: 1, 2: 2, 4: 3}))
  e2 = Edge("e2", Space(SU2(), {0: 1, 2: 4}))
  e3 = Edge("e3", Space(SU2(), {0: 1, 2: 6}))

  tree = FusionTree(SU2(), (e1,), (e2, e3), ((e1, e2, e3),), (NodeType.splitting,))

  tensor = SymmetricTensor(fusion_tree=tree, degeneracy_tensors="ones")
  print(tensor)
  tensor.fuse_legs(e2, e3)
  print(tensor)
  print([deg.shape for deg in tensor.degeneracy_tensors.values()])


def test_bend():
  from symmnet.categories import SU2

  tree = left_aligned_tree(SU2(), 3, Space(SU2(), {1: 2}))
  tensor = SymmetricTensor(tree, degeneracy_tensors="ones")
  print(tensor)
  tensor.bend_leg(tree.domain[-1], end="right")
  print(tensor)
  tensor.fuse_legs(tree.domain[0], tree.domain[1])
  print(tensor)
  tensor.fuse_legs(tree.codomain[0], tree.codomain[1])
  print(tensor)

def test_svd():
  from symmnet.categories import SU2

  tree = left_aligned_tree(SU2(), 5, Space(SU2(), {1 : 1, 2 : 1}))
  tensor = SymmetricTensor(tree, degeneracy_tensors="ones")
  print(tensor) 
  #for i in range(4,1, -1):
  #  print(i,i-1)
  #  tensor.fuse_legs(tree.domain[i],tree.domain[i-1])
  tensor.fuse_to_operator()
  print(tensor)


def test_bubble():
  from symmnet.categories import Fib
  sp = Space(Fib(), {1: 1, 3: 1})
  p,q = Edge("p", sp), Edge("q", sp)
  x,y = Edge("x", sp), Edge("y", sp)
  tree = FusionTree(
    Fib(), (p,), (q,), ((p,x,y), (x,y,q)), (NodeType.splitting, NodeType.fusion)
  )
  tensor = SymmetricTensor(tree, "ones")
  print(tensor.fusion_tree.nodes)
  print(tensor)
  tensor.remove_bubble()
  print(tensor.fusion_tree.nodes)
  print(tensor)

def test_two_bubbles_in_series():
  print("DObule bubble ")
  from symmnet.categories import SU2

  cat = SU2()
  sp = Space(cat, {1: 1, 3: 1})
  sp2 = Space(cat, {1 : 1})

  p, q = Edge("p", sp), Edge("q", sp2)
  x1, y1, x2, y2 = (Edge(n, None) for n in ("x1", "y1", "x2", "y2"))
  m = Edge("m")
  tree = FusionTree(
    cat, (p,), (q,),
    ((p, x1, m), (m, y1, y2), (y1, y2, x2 ), (x1,x2, q)),
    (NodeType.splitting, NodeType.splitting, NodeType.fusion, NodeType.fusion),
  )
  tensor = SymmetricTensor(tree, "ones")
  print(tensor.fusion_tree.charge_assignments())
  print(tensor)
  tensor.remove_bubble()
  print(tensor)
  tensor.remove_bubble()
  print(tensor)

from symmnet.categories import SU2, Fib

def test_operator_contraction():
  # Tests the TL-projector really is a projector thereof
  from symmnet.fusiontree_v2 import four_operator_tree, draw
  cat = Fib()
  tree = four_operator_tree(cat, space=Space(cat, {Fib.TAU : 1})) # 1/2 on every leg like for the projectors
  tensor = SymmetricTensor(tree, {
    charge_key(assignment): np.full(
      (1, 1, 1, 1),
      0.0 if assignment[tree.internal_edges[0]] == Fib.VAC else 1.0,
      dtype=complex,
    )
    for assignment in tree.charge_assignments()
  })
  import copy
  print(draw(tensor.fusion_tree))
  print(tensor)
  t2 = copy.deepcopy(tensor)
  tensor.fuse_legs(tensor.codomain[0], tensor.codomain[1])
  print(draw(tensor.fusion_tree))
  print(tensor)
  t2.fuse_legs(t2.domain[0],t2.domain[1])
  print(draw(t2.fusion_tree))
  print(t2)
  new_tensor = tensor.insert(t2, tensor.codomain[0], t2.domain[0])
  print(draw(new_tensor.fusion_tree))
  print(new_tensor)
  print(new_tensor.fuse_to_operator())
  print(new_tensor)

def build_su2_mps_parts(n:int=6): # Yeah n is doubled here for reasons (laziness)
  cat = SU2()
  phys_space = Space(cat, {1:1})
  phys_edges = [Edge(f"p{i}", phys_space) for i in range(2*n)]  # Physical spaces are 1/2
  cur = Space(cat, {0:1}) # leftmost space
  bond_edges = [Edge("b0", cur)] + [Edge(f"b{i}", cur := cur * phys_space) for i in range(1,n)]
  cur = Space(cat, {0:1})
  bond_right = [Edge("brN",cur)]+[Edge(f"rb{i}", cur := cur * phys_space) for i in range(n-1,0,-1)]
  bond_right.reverse()
  return phys_edges, bond_edges + bond_right



def test_mps(n:int=6):
  phys,bonds = build_su2_mps_parts(n)
  tensors = []
  for i in range(len(phys)-1):
    cat = SU2()
    ftree = FusionTree(cat, domain=(bonds[i],),codomain=(phys[i],bonds[i+1],), nodes=((bonds[i],phys[i],bonds[i+1]),) ,directions=(NodeType.splitting,))
    tensors.append(SymmetricTensor(ftree, "random"))

  print(tensors[-1])
  return tensors

def construct_xxx_mpo():
  cat = SU2()
  from symmnet.fusiontree_v2 import four_operator_tree, draw
  phys_space = Space(cat, {1:1})
  bond_space = Space(cat, {0 : 2, 2 : 1})
  domain=(Edge("bl", bond_space),Edge("pb", phys_space))
  codomain=(Edge("pt", phys_space), Edge("br", bond_space))
  internal = Edge("jint", None)
  tree= FusionTree(category=cat, domain=domain, codomain=codomain, 
                    nodes=((domain[0],domain[1],internal), (internal, codomain[0], codomain[1])),
                    directions=(NodeType.fusion, NodeType.splitting))
  #tensor = SymmetricTensor(tree, "ones")
  blocks = {}
  for assignment in tree.charge_assignments():
    outer = tuple(assignment[e] for e in tree.boundary)
    internal = tuple(assignment[e] for e in tree.internal_edges)
    #print(outer)
    #print(internal)
    key = charge_key(assignment)

    if outer == (0, 1, 1, 0) and internal == (1,):
        blocks[key] = np.array([[[[1.0, 0.0]]], [[[0.0, 1.0]]]], dtype=complex)

    elif outer == (0, 1, 1, 2) and internal == (1,):
        blocks[key] = np.array([[[[1.0]]], [[[0.0]]]], dtype=complex)

    elif outer == (2, 1, 1, 0) and internal == (1,):
        blocks[key] = np.array([[[[1.0, -.75]]]], dtype=complex)

    elif outer == (2, 1, 1, 2) and internal == (1,):
        blocks[key] = np.array([[[[0.0]]]], dtype=complex)

    elif outer == (2, 1, 1, 2) and internal == (3,):
        blocks[key] = np.array([[[[0.0]]]], dtype=complex)

  tensor = SymmetricTensor(tree, blocks)
  #print(tensor)
  return tensor

def construct_xxx_left_right_mpos():
  cat = SU2()
  from symmnet.fusiontree_v2 import four_operator_tree, draw
  phys_space = Space(cat, {1:1})
  bond_space = Space(cat, {0 : 1})
  bond_space_01 = Space(cat, {0 : 2, 2 : 1})
  domain_l=(Edge("bl", bond_space),Edge("pb", phys_space))
  codomain_l=(Edge("pt", phys_space), Edge("br", bond_space_01))
  internal = Edge("jint", None)
  tree_l= FusionTree(category=cat, domain=domain_l, codomain=codomain_l, 
                    nodes=((domain_l[0],domain_l[1],internal), (internal, codomain_l[0], codomain_l[1])),
                    directions=(NodeType.fusion, NodeType.splitting))
  #tensor = SymmetricTensor(tree, "ones")
  blocks = {}
  for assignment in tree_l.charge_assignments():
    outer = tuple(assignment[e] for e in tree_l.boundary)
    internal = tuple(assignment[e] for e in tree_l.internal_edges)
    #print(outer)
    #print(internal)
    key = charge_key(assignment)

    if outer == (0, 1, 1, 0) and internal == (1,):
        blocks[key] = np.array([[[[1.0, 0.0]]]], dtype=complex)

    elif outer == (0, 1, 1, 2) and internal == (1,):
        blocks[key] = np.array([[[[1.0]]]], dtype=complex)

#    elif outer == (2, 1, 1, 0) and internal == (1,):
#        blocks[key] = np.array([[[[1.0, -.75]]]], dtype=complex)
#
#    elif outer == (2, 1, 1, 2) and internal == (1,):
#        blocks[key] = np.array([[[[0.0]]]], dtype=complex)
#
#    elif outer == (2, 1, 1, 2) and internal == (3,):
#        blocks[key] = np.array([[[[0.0]]]], dtype=complex)

  tensor_l = SymmetricTensor(tree_l, blocks)
  #print(tensor_l)
  domain_r=(Edge("bl", bond_space_01),Edge("pb", phys_space))
  codomain_r=(Edge("pt", phys_space), Edge("br", bond_space))
  internal = Edge("jint", None)
  tree_r= FusionTree(category=cat, domain=domain_r, codomain=codomain_r, 
                    nodes=((domain_r[0],domain_r[1],internal), (internal, codomain_r[0], codomain_r[1])),
                    directions=(NodeType.fusion, NodeType.splitting))
  blocks = {}
  for assignment in tree_r.charge_assignments():
    outer = tuple(assignment[e] for e in tree_r.boundary)
    internal = tuple(assignment[e] for e in tree_r.internal_edges)
    #print(outer)
    #print(internal)
    key = charge_key(assignment)

    if outer == (0, 1, 1, 0) and internal == (1,):
        blocks[key] = np.array([[[[0.0, 1.0]]]], dtype=complex)

    elif outer == (2, 1, 1, 0) and internal == (1,):
        blocks[key] = np.array([[[[-3/4]]]], dtype=complex)
  tensor_r = SymmetricTensor(tree_r, blocks)
  return tensor_l, tensor_r

def apply_mpo(mps, mpos):
  tree = lambda t: t.fusion_tree

  X = mps[0].contract(mpos[0], [tree(mps[0]).codomain[0]], [tree(mpos[0]).domain[1]], prefix_other="w0:")
  for i in range(1, len(mps)):
    X = X.contract(mps[i], [tree(X).codomain[-1]], [tree(mps[i]).domain[0]], prefix_other=f"m{i}:")
    t = tree(X)
    X = X.contract(mpos[i], [t.codomain[-3], t.codomain[-2]], list(tree(mpos[i]).domain), prefix_other=f"w{i}:")
  return X

from symmnet.fusiontree_v2 import draw
import copy
if __name__ == "__main__":
  #test_fmove_fib()
  #test_bend()
  #test_svd()
  #print("+=====+ Bubble +======+")
  #test_bubble()
 # test_two_bubbles_in_series()
  #test_random_paper_things()
  #test_operator_contraction()
  mpst = test_mps(3)
  print(len(mpst))
  mpo_tensor = construct_xxx_mpo()
  l,r = construct_xxx_left_right_mpos()
  mpots = [l] + [mpo_tensor] * 4 + [r]
  apply_mpo(mpst, mpots)
  #lt : SymmetricTensor = mpst[0]
  #ltc = copy.deepcopy(lt)
  #ltc.conjugate()
  #print(lt)
  #print(l)
  #print(draw(ltc.fusion_tree))
  #lb = lt.insert(l, lt.codomain[0], l.domain[1])
  #print(lb)
  #print(draw(lb.fusion_tree))
  #lb.insert(ltc, lb.codomain[0], ltc.domain[0]) #TODO: dynamic renaming of edges