from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, replace
from enum import Enum, auto
from itertools import product
from typing import Literal

from symmnet.categories import FusionCategory, Space, unit_space

type Sector = Hashable


@dataclass(frozen=True, eq=False, slots=True)
class Edge:
  id: int | str  # This is just for debug since we hae eq=False
  space: Space | None = None

  def __repr__(self):
    return f"E{self.id}({self.space})"

  @property
  def sectors(self) -> tuple[Sector, ...] | None:
    return None if self.space is None else self.space.sectors

  def degeneracy(self, sector: Sector) -> int:
    assert self.space is not None
    return self.space.degeneracy(sector)

  def __eq__(self, other):
    return (self.id == other.id) and (self.space == other.space)

  def __hash__(self):
    return hash((self.id, self.space))


class NodeType(Enum):
  splitting = auto()
  fusion = auto()


type Trivalent = tuple[Edge, Edge, Edge]


def _node_ports(node:Trivalent, direction:NodeType) -> tuple[tuple[Edge,...], tuple[Edge,...]]:
  if direction == NodeType.fusion:
    return node[:2], node[2:]
  if direction == NodeType.splitting:
    return node[:1], node[1:]
  raise ValueError(f"Unknown node direction: {direction!r}")


class FusionTree:
  def __init__(
    self,
    category: FusionCategory,
    domain: tuple[Edge, ...],
    codomain: tuple[Edge, ...],
    nodes: tuple[Trivalent, ...],
    directions: tuple[NodeType, ...],
  ) -> None:
    self.category = category
    self.domain = tuple(domain)
    self.codomain = tuple(codomain)
    self.nodes: list[Trivalent] = [tuple(node) for node in nodes]
    self.directions: list[NodeType] = list(directions)
    self._charge_assignments_cache: tuple[dict[Edge, Sector], ...] | None = None
    self.recompute = True
    self._validate()

  @property
  def boundary(self) -> tuple[Edge, ...]: return self.domain + self.codomain

  @property
  def edges(self) -> tuple[Edge, ...]:
    ordered: dict[Edge, None] = {}
    for edge in self.boundary:
      ordered.setdefault(edge, None)
    for node in self.nodes:
      for edge in node:
        ordered.setdefault(edge, None)
    return tuple(ordered)

  @property
  def internal_edges(self) -> tuple[Edge, ...]:
    return tuple(edge for edge in self.edges if edge not in set(self.boundary))

  def _validate(self) -> None:
    if len(self.nodes) != len(self.directions):
      raise ValueError("Every node must have a direction ")
    if len(set(self.boundary)) != len(self.boundary):
      raise ValueError("Edges must be uniquely identified on the open legs")

  @property
  def axis_of(self) -> dict[Edge, int]:
    return {edge: i for i, edge in enumerate(self.boundary)}

  def axes(self, edges:Sequence[Edge]) -> tuple[int, ...]:
    return tuple(self.axis_of[e] for e in edges)

  @staticmethod
  def _roles(node, direction:NodeType) -> tuple[Edge, Edge, Edge]:
    if direction == NodeType.fusion:
      return node[0], node[1], node[2]
    else:
      return node[1], node[2], node[0]

  def charge_assignments(self, force=True) -> tuple[dict[Edge, Sector], ...]:
    #if self._charge_assignments_cache is not None and not self.recompute and not force:
    #  return self._charge_assignments_cache

    edges = self.edges
    #given = [e for e  in edges if e.space is not None]#in edges if e.space is not None]  # Ignore dummiues where
    counts = Counter(e for node in self.nodes for e in node)
    given = [e for e in edges if e.space is not None and counts[e] == 1]

    results = []
    for values in product(*(e.sectors for e in given)):
      for full in self._complete(dict(zip(given, values)), edges):
        results.append({e: full[e] for e in edges})
    self._charge_assignments_cache = tuple(results)
    self.recompute = False
    return self._charge_assignments_cache

  def _complete(self, partial: dict[Edge, Sector], edges: tuple[Edge, ...]) -> list[dict[Edge, Sector]]:
    cat = self.category
    open_node = None
    for node, direction in zip(self.nodes, self.directions):
      l, r, p = self._roles(node, direction)
      missing = [e for e in (l, r, p) if e not in partial]
      if not missing:
        if cat.N(partial[l], partial[r], partial[p]) == 0:
          return []
      elif len(missing) == 1 and open_node is None:
        open_node = (l, r, p, missing[0])

    if open_node is None:
      if len(partial) != len(edges):
        raise ValueError(f"Could not infer sectors for every internal edge from the boundary sectors, {partial} vs {edges}")
      return [partial]

    l, r, p, m = open_node
    if m is p:
      candidates = cat.fusion_outcomes(partial[l], partial[r])
    elif m is r:
      candidates = cat.fusion_outcomes(cat.dual(partial[l]), partial[p])
    else:  # m is l
      candidates = cat.fusion_outcomes(partial[p], cat.dual(partial[r]))

    out = []
    for sector in dict.fromkeys(candidates):  # dedupe, keep order
      trial = {**partial, m: sector}
      if cat.N(trial[l], trial[r], trial[p]) > 0:
        out.extend(self._complete(trial, edges))
    return out

  @property
  def internal_charge_sectors(self) -> tuple[dict[Edge, Sector], ...]:
    internal_edges = self.internal_edges
    unique: dict[tuple[Sector, ...], dict[Edge, Sector]] = {}
    for assignment in self.charge_assignments():
      values = tuple(assignment[edge] for edge in internal_edges)
      unique.setdefault(values, dict(zip(internal_edges, values)))
    return tuple(unique.values())

  def path_between_edges(self, edge1: Edge, edge2: Edge) -> list[Edge]:
    nodes = self.nodes
    start = next((i for i, node in enumerate(nodes) if edge1 in node), None)
    target = next((i for i, node in enumerate(nodes) if edge2 in node), None)
    if start is None or target is None:
      raise ValueError("Both edges must be connected to the fusion tree.")
    if start == target:
      return []

    internal_edges = set(self.internal_edges)
    previous: dict[int, tuple[int, Edge]] = {}
    queue = deque([start])
    visited = {start}
    while queue and target not in visited:
      current = queue.popleft()
      for edge in nodes[current]:
        if edge not in internal_edges:
          continue
        for neighbor, neighbor_node in enumerate(nodes):
          if neighbor not in visited and edge in neighbor_node:
            visited.add(neighbor)
            previous[neighbor] = (current, edge)
            queue.append(neighbor)

    if target not in visited:
      raise ValueError("No connected path between the requested edges.")

    path = []
    current = target
    while current != start:
      current, edge = previous[current]
      path.append(edge)
    path.reverse()
    return path

  def rmove(self, node_index: int) -> None:
    node, direction = self.nodes[node_index], self.directions[node_index]
    l,r,p = self._roles(node, direction)
    if self.directions[node_index] == NodeType.fusion:  # TODO: here a vertex class would be nice. Maybe?
      moved_node = (r,l,p)
    else:
      moved_node = (p,r,l)

    candidate_nodes = self.nodes.copy()
    candidate_nodes[node_index] = moved_node

    domain, codomain = list(self.domain), list(self.codomain)
    if l in domain and r in domain:
      legs = domain
    elif l in codomain and r in codomain:
      legs = codomain
    else:
      raise NotImplementedError("R move needs samesided legs, bend first.")

    i, j = legs.index(l), legs.index(r)
    legs[i], legs[j] = legs[j], legs[i]

    candidate_nodes = self.nodes.copy()
    candidate_nodes[node_index] = moved_node
    self.nodes = candidate_nodes
    self.domain = tuple(domain)
    self.codomain = tuple(codomain)
    self._charge_assignments_cache = None
    self.recompute = True

  def fmove(self, edge: Edge) -> None:
    node_indices = [index for index, node in enumerate(self.nodes) if edge in node]
    if edge in self.boundary or len(node_indices) != 2:
      raise ValueError("fmove can only be called on a joining edge of two noes that is also internal")

    node_0, node_1 = (self.nodes[index] for index in node_indices)
    direction_0, direction_1 = (self.directions[index] for index in node_indices)
    port_0, port_1 = node_0.index(edge), node_1.index(edge)
    a, b, c = node_0
    d, e, f = node_1

    rewrites: dict[tuple[NodeType, NodeType, int, int], tuple[Trivalent, Trivalent]] = {
      (NodeType.fusion, NodeType.fusion, 1, 2): ((a, d, b), (b, e, c)),
      (NodeType.fusion, NodeType.fusion, 2, 0): ((a, c, f), (b, e, c)),
    }

    key = direction_0, direction_1, port_0, port_1
    if key not in rewrites:
      raise NotImplementedError(f"F-move is not implemented for directions and ports {key}.")
    new_node_0, new_node_1 = rewrites[key]
    new_directions = self.directions.copy()
    if key == (NodeType.splitting, NodeType.fusion, 2, 0):
      new_directions[node_indices[0]] = NodeType.fusion
      new_directions[node_indices[1]] = NodeType.splitting

    candidate_nodes = self.nodes.copy()
    candidate_nodes[node_indices[0]] = new_node_0
    candidate_nodes[node_indices[1]] = new_node_1
    candidate_tree = FusionTree(
      category=self.category,
      domain=self.domain,
      codomain=self.codomain,
      nodes=tuple(candidate_nodes),
      directions=tuple(new_directions),
    )
    self.nodes = candidate_tree.nodes
    self.directions = candidate_tree.directions
    self._charge_assignments_cache = None
    self.recompute = True # TODO: get rid of this
    self._charge_assignments_cache = None
    if key in legs: 
      return legs[key], key in forward
    return None

  def _substitute_edge(self, old:Edge, new:Edge) -> None:
    self.nodes = [tuple(new if e is old else e for e in node) for node in self.nodes]
    self.domain = tuple(new if e is old else e for e in self.domain)
    self.codomain = tuple(new if e is old else e for e in self.codomain)

  def fuse_legs(self, edge1:Edge, edge2:Edge) -> tuple[Edge,Edge,bool]:
    assert self._legs_are_adjacent(edge1, edge2)
    # Technically we can also implement this one with F-moves. But adjacency is enough here, we want to keep these functions atomic
    k = next(i for i, node in enumerate(self.nodes) if edge1 in node and edge2 in node)
    # print(f"Debug: node_index={k}")
    n, dir = self.nodes[k], self.directions[k]
    parent_edge = n[2] if dir == NodeType.fusion else n[0]
    side_name = "domain" if edge1 in self.domain else "codomain"
    # side = self.domain if edge1 in self.domain else self.codomain
    side = list(getattr(self, side_name))
    i = min(side.index(edge1), side.index(edge2))
    assert {side[i], side[i + 1]} == {edge1, edge2}  # Move to before
    assert edge1.space is not None and edge2.space is not None
    fspace = edge1.space * edge2.space
    vac = None
    fused_name = f"fuse_{edge1.id}{edge2.id}"
    if parent_edge in self.boundary:
      fused = Edge(f"fuse_{edge1.id}{edge2.id}", fspace)
      vac = Edge("vac", unit_space(self.category))  # Fix cat
      nn = (fused, vac, parent_edge) if dir == NodeType.fusion else (parent_edge, vac, fused)
      self.nodes = self.nodes[:k] + [nn] + self.nodes[k + 1 :]  # TODO why
    else:
      fused = replace(parent_edge, id=fused_name, space=fspace)
      del self.nodes[k]
      del self.directions[k]
      self._substitute_edge(parent_edge, fused)
    self.recompute = True
    side[i : i + 2] = [fused]
    setattr(self, side_name, tuple(side))
    return fused, parent_edge, vac is not None
    # fused_name = f"fuse_{edge1.id}{edge2.id}" # If parent is an open leg we need a new name else we reuse parent TODO
    # fused_edge = Edge(
    #  fused_name,
    #  space = edge1.space * edge2.space,  # Maybe None
    # )
    # del self.nodes[k]
    # del self.directions[k]
    # self.domain = [e for e in self.domain if e not in (edge1, edge2)]
    # Again we would need the internal or external logic here, assume it was external
    # self.domain = [e for e in self.domain if e is not parent_edge]

  def _legs_are_adjacent(self, edge1, edge2: Edge) -> bool:
    for n, d in zip(self.nodes, self.directions):
      l, r, p = self._roles(n, d)
      if {l.id, r.id} == {edge1.id, edge2.id}:
        return True
    else:
      return False

  def _node_is_admissible(
    self,
    node: Trivalent,
    direction: NodeType,
    assignment: dict[Edge, Sector],
  ) -> bool:
    if direction == NodeType.fusion: left, right, output = node # [:2]
    else: output, left, right = node
    return self.category.N(assignment[left], assignment[right], assignment[output]) > 0

  # TODO: this only works if it is already in a position to be split back
  def reverse_extremal_leg(self, leg: Edge, end: str) -> None:  # TODO info for tensor
    # assert leg is on rightmost or leftmost side
    # assert leg is in boundary
    side_name = "domain" if leg in self.domain else "codomain" if leg in self.codomain else None
    other_name = "codomain" if side_name == "domain" else "domain"
    side, other = list(getattr(self, side_name)), list(getattr(self, other_name))
    k = next(i for i, node in enumerate(self.nodes) if leg in node)
    node, dir = self.nodes[k], self.directions[k]
    left, right, par = self._roles(node, dir)

    bent = Edge(f"{leg.id}*", leg.space.dual())
    children = (par, bent) if end == "right" else (bent, par)
    sibling = right if leg is left else left

    def _set_pair(_k, _node, _dir):  # TODO move out
      self.nodes[_k], self.directions[k] = _node, _dir

    if dir == NodeType.fusion:
      _set_pair(k, (sibling, *children), NodeType.splitting)
    else:
      _set_pair(k, (*children, sibling), NodeType.fusion)

    side.remove(leg)
    other.append(bent) if end == "right" else other.insert(0, bent)
    setattr(self, side_name, tuple(side))
    setattr(self, other_name, tuple(other))
    self.recompute = True
    # self._validate()
    return (leg, bent, sibling, par)

  # Collapses one bubble p -> (x,y) -> q into the identity
  def remove_bubble(self):
    for i, (u, ud) in enumerate(zip(self.nodes, self.directions)):
      for j, (l, ld) in enumerate(zip(self.nodes, self.directions)):
        if ud == NodeType.splitting and ld == NodeType.fusion and u[1:] == l[:2]:  # Bubble detected (i hope this works)
          p, (x, y), q = u[0], u[1:], l[2]
          for k in [i,j] if i > j else [j,i]: # Order matters since the size reduces
            del self.nodes[k], self.directions[k]
          if p in self.boundary and q in self.boundary:  # We need to adapt using a vac charge because this is the only avaialbe tree /bubble here
            vac = Edge("vac", unit_space(self.category))
            self.nodes.append((p, vac, q))
            self.directions.append(NodeType.fusion)  # This is our convention? TODO
          else:  # Only one is boundary and these should be equivalent cases
            keep = q if q in self.boundary else p
            self._substitute_edge(q if keep is p else p, keep)

          self.recompute = True
          self._validate()
          return x, y, p, q
    return None

  @staticmethod
  def insert(tree: FusionTree, other : FusionTree, a : Edge, b : Edge) -> FusionTree:
    #assert tree.category == other.category, f"Was: {tree.category} vs {other.category}" SOmething is wrong with __eq__ for cats
    # assert the localized (all are adjacent to be fused) condition here so we dont have to check
    assert a.space == b.space, f"Were: {a.space} vs {b.space}"
    assert (a in tree.codomain and b in other.domain) or (a in tree.domain and b in other.codomain), \
      f"Failure: a={a} (tree.domain: {a in tree.domain}, tree.codomain: {a in tree.codomain}), " \
      f"b={b} (other.domain: {b in other.domain}, other.codomain: {b in other.codomain})"

    assert not set(tree.edges) & set(other.edges), "rename the edges of the trees when inserting TODO hash?"
    def splice(ee,i,ff): id = ee.index(i); l,r = ee[:id],ee[id+1:]; return l + ff + r
    def delta(nn,a,b): return tuple(a if e is b else e for e in nn)
    new_nodes = [delta(node,a,b) for node in other.nodes] # other or self? does it matter? do we need both?
    domain,codomain = tuple(),tuple()
    if a in tree.domain:
      domain = splice(tree.domain, a, other.domain)
      codomain = splice(other.codomain, b, tree.codomain)
    elif a in tree.codomain: # I think lower and upper is harder than this 
      domain = splice(other.domain, b, tree.domain)
      codomain = splice(tree.codomain, a, other.codomain)
    return FusionTree(
      other.category,
      #drop1(tree.domain, a) + drop1(other.domain, b),
      #drop1(tree.codomain, a) + drop1(other.codomain, b), # These wrok regardless
      domain,
      codomain,
      tuple(tree.nodes) + tuple(new_nodes),
      tuple(tree.directions) + tuple(other.directions)
    )

  def invert_fusion_tree(self) -> FusionTree:
    domain = self.codomain
    codomain = self.domain
    nodes = tuple(reversed([(t[1], t[2], t[0]) if d == NodeType.splitting else (t[2],t[0],t[1]) for t,d in zip(self.nodes, self.directions)]))
    #nodes = tuple(reversed([(t[1], t[2], t[0]) for t in self.nodes]))
    directions = tuple(
      NodeType.splitting if d == NodeType.fusion else NodeType.fusion for d in reversed(self.directions)
    )
    return FusionTree(
      category=self.category,
      domain=domain,
      codomain=codomain,
      nodes=nodes,
      directions=directions
    )

  def dagger(self) -> FusionTree:
    nodes = []
    for node, d in zip(self.nodes, self.directions):
      l, r, p = self._roles(node, d)
      nodes.append((p, l, r) if d == NodeType.fusion else (l, r, p))
    return FusionTree(self.category, self.codomain, self.domain,
                      tuple(nodes), directions = tuple(
      NodeType.splitting if d == NodeType.fusion else NodeType.fusion for d in reversed(self.directions)))

  def _spine_moves(self, side:str="left") -> list[Edge]:
    """returns empty if the tree is `side` aligned, otherwise returns a list of moves to F-move it to an aligned form"""
    # We go down the hypothetical spine of the left-algined tree
    nodes = [(self._roles(n, d), d) for n, d in zip(self.nodes, self.directions)]
    node_with_parent = {(p, d): (l, r) for (l, r, p), d in nodes}
    is_child = {(e, d) for (l, r, _), d in nodes for e in (l, r)}
    moves = []
    for (l, r, p), d in nodes:
      if (p, d) in is_child: continue # Cause not a root
      while True:
        spine,off = (l,r) if side == "left" else (r,l)
        if (off, d) in node_with_parent: # Subtree to the right -> we rotate up
          moves.append(r)
        if (spine, d) not in node_with_parent: # left is a leaaf : we are done
          break
        l, r = node_with_parent[(spine, d)] # go down
    return moves 

  @staticmethod # TODO: comb for spaces too?
  def _comb(legs, root, tag):
    prods = [Edge(f"{tag}{k}") for k in range(len(legs) - 2)] + [root]
    return list(zip([legs[0], *prods[:-1]], legs[1:], prods))

  @staticmethod
  def default(cat:FusionCategory, domain:tuple[Edge,...], codomain:tuple[Edge,...]) -> FusionTree:
    n,m = len(domain),len(codomain)
    if n == 0: domain = (Edge("vac_d", unit_space(cat)),)
    if m == 0: codomain = (Edge("vac_c", unit_space(cat)),)
    if n == 1 and m == 1: nodes,dirs = [(domain[0], Edge("vac", unit_space(cat)), codomain[0])], [NodeType.fusion] # TODO: convention
    else:
      if n == 1: coupled = domain[0]
      elif m == 1: coupled = codomain[0]
      else: coupled = Edge("coupled")
      nodes,dirs = [],[]
      if n >= 2:
        nodes += FusionTree._comb(domain, coupled, "f")
        dirs += [NodeType.fusion] * (n - 1)
      if m >= 2:
        nodes += [(p, l, r) for l, r, p in FusionTree._comb(codomain, coupled, "s")] # Cnj cmb TDD
        dirs += [NodeType.splitting] * (m - 1)
    return FusionTree(cat , domain, codomain, tuple(nodes), tuple(dirs))


  internal = tuple(Edge(f"{prefix}_i{i}") for i in range(n - 2))
  comp = internal + (codomain,)

  nodes = []
  left = domain[0]
  for right, out in zip(domain[1:], comp):
    nodes.append((left, right, out))
    left = out

  return FusionTree(category=category, domain=domain, codomain=(codomain,), nodes=tuple(nodes), directions=(NodeType.fusion,) * (n - 1))

def four_operator_tree(category, space: Space, prefix:str="") -> FusionTree:
  domain = tuple(Edge(f"{prefix}_d{i}", space) for i in range(2))
  codomain = tuple(Edge(f"{prefix}_c{i}", space) for i in range(2))
  internal = Edge(f"{prefix}_i0", None)
  return FusionTree(category=category, domain=domain,codomain=codomain, 
                    nodes=((domain[0],domain[1],internal), (internal, codomain[0], codomain[1])),
                    directions=(NodeType.fusion, NodeType.splitting))


def test_paper_su2_charge_sectors():
  from symmnet.categories import SU2
  category = SU2()
  j1, j2, j3, j4 = (Edge(f"j{i}", Space(category, {0 : 1, 2 : 1})) for i in range(1,5))
  j12 = Edge("j12", None)
  tree = FusionTree(
    category=category,
    domain=(j1, j2, j3),
    codomain=(j4,),
    nodes=(
      (j1, j2, j12),
      (j12, j3, j4),
    ),
    directions=(NodeType.fusion, NodeType.fusion),
  )

  paper_assignments = sorted(
    (
      assignment[j12],
      assignment[j1],
      assignment[j2],
      assignment[j3],
      assignment[j4],
    )
    for assignment in tree.charge_assignments()
  )

  assert paper_assignments == [
    (0, 0, 0, 0, 0),
    (0, 0, 0, 2, 2),
    (0, 2, 2, 0, 0),
    (0, 2, 2, 2, 2),
    (2, 0, 2, 0, 2),
    (2, 0, 2, 2, 0),
    (2, 0, 2, 2, 2),
    (2, 2, 0, 0, 2),
    (2, 2, 0, 2, 0),
    (2, 2, 0, 2, 2),
    (2, 2, 2, 0, 2),
    (2, 2, 2, 2, 0),
    (2, 2, 2, 2, 2),
    (4, 2, 2, 2, 2),
  ]


def test_bubble():
  from symmnet.categories import Fib
  sp = Space(Fib(), {1: 1, 3: 1})
  p,q = Edge("p", sp), Edge("q", sp)
  x,y = Edge("x", sp), Edge("y", sp)
  tree = FusionTree(
    Fib(), (p,), (q,), ((p,x,y), (x,y,q)), (NodeType.splitting, NodeType.fusion)
  )
  print(tree.nodes)
  tree.remove_bubble()
  print(tree.nodes)

def test_two_bubbles_in_series():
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
  print(tree.nodes)
  print(draw(tree))
  tree.remove_bubble()
  print(tree.nodes)
  tree.remove_bubble()
  print(tree.nodes)
  print(tree.directions)
  print(tree.charge_assignments())
  print(tree.domain)
  print(tree.codomain)

from symmnet.categories import SU2

def test_table_45():

  # Example Tables 4 and 5
  e1 = Edge("e1", Space(SU2(), {0: 1, 2: 2, 4: 3}))
  e2 = Edge("e2", Space(SU2(), {0: 1, 2: 4}))
  e3 = Edge("e3", Space(SU2(), {0: 1, 2: 6}))

  tree = FusionTree(SU2(), (e1,), (e2, e3), ((e1, e2, e3),), (NodeType.splitting,))

  print("Before fuse:", tree.nodes)
  print("Old charges: ", tree.charge_assignments())
  print(draw(tree))
  print(tree.codomain)
  tree.fuse_legs(e2, e3)
  print("After fuse: ", tree.nodes)
  print("CodomainL",tree.codomain)
  print("New charges:", tree.charge_assignments())
  print(draw(tree)) # Fails on vacuum edges still

def test_insert():
  cat = SU2()
  sp = Space(cat, {1: 1, 2: 1})

  lower = left_aligned_tree(SU2(), 3, sp, prefix="a")
  upper = left_aligned_tree(SU2(), 4, sp, prefix="b")
  new = insert(lower, upper, lower.domain[-2], upper.codomain[-1])
  print(new.nodes)
  print(draw(new))



def test_invert():
  from symmnet.categories import Fib
  V = Space(
    category=Fib(),
    multiplicities={
      Fib.TAU: 1,
    },
  )
  j1, j2, j3, j4 = (Edge(f"e{i}", V) for i in range(4))
  j12 = Edge("j12", None)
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
  print(draw(tree))
  print(tree.nodes)
  print(tree.charge_assignments())
  ntree = tree.invert_fusion_tree()
  print(ntree.nodes)
  print(draw(ntree))
  print(ntree.charge_assignments())

def random_fusion_tree(cat, n, leaf_space, root_space):
  import numpy as np
  rng =  np.random.default_rng()
  domain = [Edge(f"d{i}", leaf_space) for i in range(n)]
  items, nodes = list(domain), []
  while len(items) > 2:
    i = int(rng.integers(len(items)-1))
    nodes.append((items[i], items[i + 1], Edge(f"i{len(nodes)}")))
    items[i : i + 2] = [nodes[-1][2]]
  root = Edge("c", root_space)
  nodes.append((items[0], items[1], root))
  return FusionTree(cat, tuple(domain), (root,), tuple(nodes), (NodeType.fusion,) * (n - 1))


if __name__ == "__main__":
  #test_bend()
  ##test_bubble()
  test_table_45()
  #test_two_bubbles_in_series()
  
  test_paper_su2_charge_sectors()
  #test_insert()
  #test_invert()