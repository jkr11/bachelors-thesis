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
    fill:str="random",
    blocks:Mapping[ChargeKey, np.ndarray]|None=None,
    *, 
    dtype=complex,
  ) -> None:
    self.dtype = dtype
    self.fusion_tree = FusionTree.default(
      cat,
      tuple([_maybe_edge(s, f"d{i}") for i, s in enumerate(domain)]),
      tuple([_maybe_edge(s, f"c{i}") for i, s in enumerate(codomain)])
    )
    self.blocks = {}
    if blocks is not None:
      self.blocks = blocks
    else:
      self.fill_random_degeneracy_tensors(type=fill, dtype=dtype) # TODO: make ret
    self._validate()


  @classmethod
  def from_tree(cls, fusiontree:FusionTree, fill:str="random", blocks:Mapping[ChargeKey, np.ndarray]|None=None, dtype=complex) -> SymmetricTensor:
    self = cls.__new__(cls) # TODO is this really how you do it?
    self.fusion_tree = fusiontree
    self.dtype = dtype
    if blocks is not None:
      self.blocks = blocks
    else:
      self.fill_random_degeneracy_tensors(fill,dtype=dtype)
    return self

  #@classmethod # TODO: split from_tree
  #def from_blocks(cls, blocks:Mapping[ChargeKey, np.ndarray]) -> SymmetricTensor:

  def _validate(self):
    ndim = len(self.fusion_tree.boundary)
    for assignment in self.fusion_tree.charge_assignments():
      deg = self.blocks[charge_key(assignment)]
      assert ndim == deg.ndim, "degenracy tensor must have same shape as full"
    tree = self.fusion_tree
    for a in tree.charge_assignments():
      key = charge_key(a)
      if key not in self.blocks:
        raise ValueError(f"missing block for {[(e.id, s) for e, s in a.items()]}")
      expected = tuple(e.degeneracy(a[e]) for e in tree.boundary)
      got = self.blocks[key].shape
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
          self.fusion_tree.category.dim(sector) * self.blocks[key].shape[axis],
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
        block = self.blocks[charge_key(assignment)]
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

  def fill_random_degeneracy_tensors(self, type:str="random", dtype=complex) -> None: # Somewhere there is a complex dtype slipping through
    rng = np.random.default_rng(seed=13371337)
    assigns = self.fusion_tree.charge_assignments()

    data = {}
    for aa in assigns:
      shape = tuple(edge.degeneracy(aa[edge]) for edge in self.fusion_tree.boundary)
      if type == "zeros":
        r_block = np.zeros(shape, dtype=dtype)
      elif type == "ones":
        r_block = np.ones(shape, dtype=dtype)
      else:
        print("random init")
        r_block = rng.standard_normal(shape).astype(dtype)/np.sqrt(2)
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

  def rmove(self, node_index:int, under:bool=False) -> None:
    assignments = self.fusion_tree.charge_assignments()
    node = self.fusion_tree.nodes[node_index]
    if self.fusion_tree.directions[node_index] == NodeType.fusion:
      a, b, c = node
    else:
      a, b, c = node[1], node[2], node[0]
    boundary = self.fusion_tree.boundary
    axes = (boundary.index(a), boundary.index(b)) if a in boundary and b in boundary else None

    self.fusion_tree.rmove(node_index)
    self.blocks = {
      charge_key(assignment): self.fusion_tree.category.R(
        assignment[a],
        assignment[b],
        assignment[c],
        under,  # TODO investigate
      )
      * (
        np.swapaxes(self.blocks[charge_key(assignment)], *axes)  # I hope this is right for axes, the programming guide does it for sure
        if axes is not None
        else self.blocks[charge_key(assignment)]
      )
      for assignment in assignments
    }

  # Well technically this is make siblings right?
  def _make_adjacent(self, edge1:Edge, edge2:Edge) -> None:
    for e in self.fusion_tree.path_between_edges(edge1, edge2):
      self.fmove(e)
    assert self.fusion_tree._legs_are_adjacent(edge1, edge2)

  def _swap_adjacent_legs(self, edge1: Edge, edge2: Edge) -> None:
    self._make_adjacent(edge1, edge2)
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

  def fuse_legs(self, edge1: Edge, edge2: Edge) -> Edge:
    #print(f"Called fuse_legs({edge1},{edge2})")
    tree = self.fusion_tree
    ax1, ax2 = tree.axes([edge1, edge2])
    assert abs(ax1 - ax2) == 1, "legs must be adjacent"  # Does this always work? end to end test this
    axis = min(ax1, ax2)
    left, right = (edge1, edge2) if ax1 < ax2 else (edge2, edge1)

    old = [(a, self.blocks[charge_key(a)]) for a in tree.charge_assignments()]
    fused, parent, vac = tree.fuse_legs(left, right)
    assert tree.axes([fused])[0] == axis

    rank_l = {s: i for i, s in enumerate(left.sectors)}
    rank_r = {s: i for i, s in enumerate(right.sectors)}

    def fuse_axis(deg, ax: int):
      s = deg.shape
      ret = deg.reshape(s[:ax] + (s[ax] * s[ax + 1],) + s[ax + 2 :])
      #print(f"Fusing {s} -> {ret.shape}")
      return ret

    new_data = {}
    for b in tree.charge_assignments():
      parts = []
      for a, block in old:
        if any(a[e] != b[e] for e in a if e in b):  # same edges must agree
          continue
        if b[fused] != a[parent]:
          continue
        parts.append(((rank_l[a[left]], rank_r[a[right]]), fuse_axis(block, axis)))

      parts.sort(key=lambda p: p[0])
      keys = [k for k, _ in parts] # ORder?
      if not parts:
        shape = [e.degeneracy(b[e]) for e in tree.boundary]
        new_data[charge_key(b)] = np.zeros(shape, dtype=self.dtype)
        continue
      result = np.concatenate([m for _, m in parts], axis=axis)
      # assert result.shape[axis] == fused.degeneracy(b[fused])
      new_data[charge_key(b)] = result

    self.blocks = new_data
    return fused

  def align(self, side:str="left") -> None:
    while moves := self.fusion_tree.spine_moves(side): 
      print(moves[0])
      self.fmove(moves[0])

  def bend_leg(self, leg:Edge, end:str="right") -> Edge: #TODO: finally look up the correct coeffs for the unnormalized verices
    self.align("right" if end == "left" else "left")
    tree, cat = self.fusion_tree, self.fusion_tree.category

    sname = "domain" if leg in tree.domain else "codomain"
    side = list(getattr(tree, sname))
    rest = [e for e in side if e is not leg]
    perm = rest + [leg] if end == "right" else [leg] + rest
    self.permute(**{f"{sname}_order": perm})
    oaxis = tree.axes([leg])[0]
    old = [(a, self.blocks[charge_key(a)]) for a in tree.charge_assignments()]

    oleg, nleg, sib, par = tree.reverse_extremal_leg(leg, end)
    naxis = tree.axes([nleg])[0]

    E = {}
    for a, block in old:
      aa = {e: s for e, s in a.items() if e is not leg}
      aa[nleg] = cat.dual(a[leg])

      factor = cat.bend_factor(a[par], a[sib])
      E[charge_key(aa)] = factor * np.moveaxis(block, oaxis, naxis)

    assert set(E) == {charge_key(a) for a in tree.charge_assignments()}
    self.blocks = E

  def remove_bubble(self) -> bool: # TODO: is this code still necessary? Maybe this can appear for monster trees?
    tree = self.fusion_tree
    old = [(a, self.blocks[charge_key(a)]) for a in tree.charge_assignments()]
    res = tree.remove_bubble()

    if res is None:
      raise RuntimeError("Somethign failed when removing bubbles")  # Just continue?
    x, y, p, q = res
    # p and q survive on their intersection due to schur
    self.blocks = {
      charge_key(b): sum(block for a, block in old if a[p] == a[q] and all(a[e] == b[e] for e in b if e in a)) for b in tree.charge_assignments()
    }
    return True

  def fuse_to_operator(self):
    tree = self.fusion_tree
    while (d := len(tree.domain)) > 1:
      self._make_adjacent(tree.domain[0], tree.domain[1])
      self.fuse_legs(tree.domain[0], tree.domain[1])
    assert len(tree.domain) == 1
    #print(draw(self.fusion_tree))
    while (c := len(tree.codomain)) > 1:
      #self._make_adjacent(tree.codomain[c - 2], tree.codomain[c - 1])
      #self.fuse_legs(tree.codomain[c - 2], tree.codomain[c - 1])
      self._make_adjacent(tree.codomain[0], tree.codomain[1])
      self.fuse_legs(tree.codomain[0], tree.codomain[1])
    assert len(tree.codomain) == 1

  def svd(self) -> tuple[SymmetricTensor, SymmetricTensor, SymmetricTensor]:
    assert len(self.fusion_tree.nodes) == 1
    UU, DD, VVt = {}, {}, {}
    for assignment in self.fusion_tree.charge_assignments():
      block = self.blocks[charge_key(assignment)]
      assert block.ndim == 2, f"Must be matrix for svd, was {block.ndim}"
      U, S, Vt = np.linalg.svd(block, full_matrices=False)
      UU[charge_key(assignment)] = U
      DD[charge_key(assignment)] = S
      VVt[charge_key(assignment)] = Vt

    # truncate nw
    # values = sorted(((s,c) for c, (_, S, _) in ))

    return (
      SymmetricTensor.from_tree(self.fusion_tree, blocks=UU), 
      SymmetricTensor.from_tree(self.fusion_tree, blocks=DD), 
      SymmetricTensor.from_tree(self.fusion_tree, blocks=VVt)
    )

  def insert(self, other: SymmetricTensor, a: Edge, b: Edge) -> SymmetricTensor:
    from symmnet.util import drop

    #print(f"Calling inser({a},{b})")
    ta, tb = self.fusion_tree, other.fusion_tree
    tn = FusionTree.insert(ta, tb, a, b)
    ax_a, ax_b = ta.axes([a])[0], tb.axes([b])[0]
    # Axes for the new degen tensors (why is this not mentioned in the papers as a step? )
    axes = drop(ta.boundary, a) + drop(tb.boundary, b)  # These can be none TODO
    perm = [axes.index(e) for e in tn.boundary] # TODO: strip out old axis code 

    data = {}
    for m in tn.charge_assignments():
      ka = charge_key({e: m[e] for e in ta.edges})
      kb = charge_key({e: (m[a] if e is b else m[e]) for e in tb.edges})
      if ka not in self.blocks or kb not in other.blocks:
        shape = tuple(e.degeneracy(m[e]) for e in tn.boundary)
        data[charge_key(m)] = np.zeros(shape, dtype=complex)
        continue
      block = np.tensordot(self.blocks[ka], other.blocks[kb], axes=(ax_a, ax_b))
      data[charge_key(m)] = np.transpose(block, perm)
    return SymmetricTensor.from_tree(tn, blocks=data)

  def conjugate(self):  #  Hmm this is inplace as well what to do
    tree = self.fusion_tree
    new_tree = self.fusion_tree.dagger()
    conj_data = {}
    # Hmm this doesnt seem as easy now
    perm = [tree.boundary.index(e) for e in new_tree.boundary]
    data = {k: np.conj(np.transpose(b, perm)) for k, b in self.blocks.items()}
    for a in self.fusion_tree.charge_assignments():
      conj_data[charge_key(a)] = self.blocks[
        charge_key(a)
      ].conjugate()  # This would be correct according to Fis25 but im not sure it is. If we had the translation function. what ami talking about
    return SymmetricTensor.from_tree(new_tree, blocks=data)

  def copy_with_fresh_edges(self, prefix: str = ""):
    from dataclasses import replace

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
  tensor = SymmetricTensor.from_tree(
    tree,
    blocks=degeneracy_tensors,
  )
  print(tensor)
  # tensor.fmove(j12)
  tensor.rmove(1, under=True)
  tensor.rmove(1, under=False)
  # Are self inverse, yes, need to do allclose for this. In fact implement allclose for these tensors no?
  print(tensor)
  print(tensor.dim)


def test_bend():
  from symmnet.categories import SU2

  tree = left_aligned_tree(SU2(), 3, Space(SU2(), {1: 2}))
  tensor = SymmetricTensor.from_tree(tree, fill="ones")
  print(tensor)
  tensor.bend_leg(tree.domain[-1], end="right")
  print(tensor)
  tensor.fuse_legs(tree.domain[0], tree.domain[1])
  print(tensor)
  tensor.fuse_legs(tree.codomain[0], tree.codomain[1])
  print(tensor)


def test_svd():
  from symmnet.categories import SU2

  tree = left_aligned_tree(SU2(), 5, Space(SU2(), {1: 1, 2: 1}))
  tensor = SymmetricTensor.from_tree(tree, fill="ones")
  print(tensor)
  # for i in range(4,1, -1):
  #  print(i,i-1)
  #  tensor.fuse_legs(tree.domain[i],tree.domain[i-1])
  tensor.fuse_to_operator()
  print(tensor)


def test_bubble():
  from symmnet.categories import Fib

  sp = Space(Fib(), {1: 1, 3: 1})
  p, q = Edge("p", sp), Edge("q", sp)
  x, y = Edge("x", sp), Edge("y", sp)
  tree = FusionTree(Fib(), (p,), (q,), ((p, x, y), (x, y, q)), (NodeType.splitting, NodeType.fusion))
  tensor = SymmetricTensor.from_tree(tree, fill="ones")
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
  sp2 = Space(cat, {1: 1})

  p, q = Edge("p", sp), Edge("q", sp2)
  x1, y1, x2, y2 = (Edge(n, None) for n in ("x1", "y1", "x2", "y2"))
  m = Edge("m")
  tree = FusionTree(
    cat,
    (p,),
    (q,),
    ((p, x1, m), (m, y1, y2), (y1, y2, x2), (x1, x2, q)),
    (NodeType.splitting, NodeType.splitting, NodeType.fusion, NodeType.fusion),
  )
  tensor = SymmetricTensor.from_tree(tree, "ones")
  print(tensor.fusion_tree.charge_assignments())
  print(tensor)
  tensor.remove_bubble()
  print(tensor)
  tensor.remove_bubble()
  print(tensor)


from symmnet.categories import SU2, Fib
import copy


from symmnet.fusiontree_v2 import four_operator_tree, draw
def test_operator_contraction():
  # Tests the TL-projector really is a projector thereof
  cat = Fib()
  #tree = four_operator_tree(cat, space=Space(cat, {Fib.TAU: 1}))  # 1/2 on every leg like for the projectors
  #tensor = SymmetricTensor.from_tree(
  #  tree,
  #  blocks={
  #    charge_key(assignment): np.full(
  #      (1, 1, 1, 1),
  #      0.0 if assignment[tree.internal_edges[0]] == Fib.VAC else 1.0,
  #      dtype=complex,
  #    )
  #    for assignment in tree.charge_assignments()
  #  },
  #)
  tau = cat.space([Fib.TAU])
  tensor = SymmetricTensor(cat, [tau,tau],[tau,tau])
  blocks={
      charge_key(assignment): np.full(
        (1, 1, 1, 1),
        0.0 if assignment[tensor.fusion_tree.internal_edges[0]] == Fib.VAC else 1.0,
        dtype=complex,
      )
      for assignment in tensor.fusion_tree.charge_assignments()
    }
  tensor.blocks = blocks
  print(draw(tensor.fusion_tree))
  print(tensor)
  t2 = copy.deepcopy(tensor)
  tensor.fuse_legs(tensor.codomain[0], tensor.codomain[1])
  print(draw(tensor.fusion_tree))
  print(tensor)
  t2.fuse_legs(t2.domain[0], t2.domain[1])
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