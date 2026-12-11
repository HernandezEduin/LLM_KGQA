from collections import defaultdict
from random import Random
from typing import Optional, Set, Tuple

from utils.kgqa_types import (
    EntityId,
    IncidenceIndex,
    NeighborIndex,
    OutgoingIndex,
    Path,
    PathList,
    RelationChain,
    RelationIndex,
    Triplet,
    TripletCollection,
    TripletList,
    TripletSet,
)

def build_incidence_index(full_graph: TripletCollection) -> Tuple[IncidenceIndex, NeighborIndex]:
    """
    Build incidence and neighbor indices for the graph.

    Args:
        full_graph (TripletCollection): The complete set of triplets in the graph.

    Returns:
        Tuple[IncidenceIndex, NeighborIndex]: Incidence and neighbor indices.
    """
    incidence = defaultdict(list)
    neighbors = defaultdict(set)

    for h, r, t in full_graph:
        # Add triplet to incidence lists (head and tail)
        incidence[h].append((h, r, t))
        incidence[t].append((h, r, t))

        # Add undirected neighbor relations
        neighbors[h].add(t)
        neighbors[t].add(h)

    return incidence, neighbors

def action_destination(current_entity: EntityId, triplet: Triplet, bidirectional: bool = False) -> EntityId:
    """Return the other endpoint of a legal action without changing its KG direction."""
    head, _, tail = triplet
    if current_entity == head:
        return tail
    if bidirectional and current_entity == tail:
        return head
    raise ValueError(f"Triplet {triplet!r} is not traversable from {current_entity!r}.")


def action_sort_key(current_entity: EntityId, triplet: Triplet) -> tuple:
    """Stable relation/destination ordering, with canonical endpoints as tie-breakers."""
    return (triplet[1], action_destination(current_entity, triplet, True), triplet[0], triplet[2])


def path_terminal_entity(start_entity: EntityId, path: Path, bidirectional: bool = False) -> EntityId:
    """Replay a canonical path in traversal order to recover its terminal entity."""
    current = start_entity
    for triplet in path:
        current = action_destination(current, triplet, bidirectional)
    return current


def build_outgoing_index(
    full_graph: TripletCollection,
    bidirectional: bool = False,
) -> OutgoingIndex:
    """Index legal actions by current entity; canonical triplets are never reversed."""
    outgoing = defaultdict(list)

    for head, relation, tail in full_graph:
        triplet = (head, relation, tail)
        outgoing[head].append(triplet)
        if bidirectional and head != tail:
            outgoing[tail].append(triplet)

    for entity in outgoing:
        outgoing[entity].sort(key=lambda triplet: action_sort_key(entity, triplet))

    return outgoing

def get_outgoing_edges(
    current_entity: EntityId,
    outgoing_index: OutgoingIndex,
) -> TripletList:
    """Return the valid directed actions from ``current_entity``."""
    return outgoing_index.get(current_entity, [])

def build_relation_index(
    full_graph: TripletCollection,
    bidirectional: bool = False,
) -> RelationIndex:
    """
    Builds an index for quick lookup of triplets based on their relation and head entity.

    Args:
        full_graph (TripletCollection): The complete set of triplets in the graph.
    Returns:
        RelationIndex: A nested dictionary where the first key is the relation, 
            the second key is the head entity, and the value is a list of triplets that match the relation and head.
    """
    relation_index: RelationIndex = {}

    for h, r, t in full_graph:
        relation_index.setdefault(r, {}).setdefault(h, []).append((h, r, t))
        if bidirectional and h != t:
            relation_index[r].setdefault(t, []).append((h, r, t))

    for relation_heads in relation_index.values():
        for entity in relation_heads:
            relation_heads[entity].sort(key=lambda triplet: action_sort_key(entity, triplet))

    return relation_index


class Grapher:
    """Graph-level relation-chain traversal with a lazily built relation index.

    Normal navigation uses the separately built outgoing-action index and does not
    require this relation-indexed representation. The index is therefore allocated
    only when demonstrations or semantic path-fidelity evaluation request it.
    """

    def __init__(self, full_graph: TripletCollection, bidirectional: bool = False) -> None:
        self.full_graph = full_graph
        self.bidirectional = bidirectional
        self._relation_index: Optional[RelationIndex] = None

    def get_relation_index(self) -> RelationIndex:
        """Build and cache the relation/head index on first use."""
        if self._relation_index is None:
            self._relation_index = build_relation_index(self.full_graph, self.bidirectional)
        return self._relation_index

    def clear_relation_index(self) -> None:
        """Release the lazily created relation index cache."""
        self._relation_index = None

    def find_paths_by_relation_chain(
        self,
        start_entity: EntityId,
        relation_chain: RelationChain,
        target_entities: Optional[Set[EntityId]] = None,
        directions: Optional[list[str]] = None,
    ) -> PathList:
        """Enumerate paths following an exact directed relation sequence.

        Every returned path starts at ``start_entity`` and follows
        ``relation_chain`` exactly. When ``target_entities`` is supplied, paths are
        retained only when their final entity belongs to that valid-answer set.
        """
        if not relation_chain:
            return []

        targets = None if target_entities is None else set(target_entities)
        relation_index = self.get_relation_index()
        frontier: list[tuple[EntityId, Path]] = [(start_entity, [])]

        if directions is not None and (
            len(directions) != len(relation_chain) or any(d not in {"->", "<-"} for d in directions)
        ):
            raise ValueError("Directions must align with the relation chain.")

        for step, relation in enumerate(relation_chain):
            next_frontier: list[tuple[EntityId, Path]] = []
            seen_paths = set()
            for current_entity, current_path in frontier:
                for triplet in relation_index.get(relation, {}).get(current_entity, []):
                    if directions is not None and current_entity != triplet[0 if directions[step] == "->" else 2]:
                        continue
                    next_path = current_path + [triplet]
                    path_key = tuple(next_path)
                    if path_key in seen_paths:
                        continue
                    seen_paths.add(path_key)
                    next_frontier.append((action_destination(current_entity, triplet, self.bidirectional), next_path))
            frontier = next_frontier
            if not frontier:
                break

        if targets is None:
            return [path for _, path in frontier]
        return [path for final_entity, path in frontier if final_entity in targets]

def random_subgraph_sampling(
    full_graph: TripletSet,
    seeds: TripletSet,
    target_size: int,
    rng_seed: int = 42,
) -> TripletList:
    """
    Perform random subgraph sampling from the full graph.

    Args:
        full_graph (TripletSet): The complete set of triplets in the graph.
        seeds (TripletSet): Initial set of triplets to include in the subgraph.
        target_size (int): Desired size of the subgraph.
        rng_seed (int): Random seed for reproducibility.

    Returns:
        TripletList: Subgraph containing the sampled triplets.
    """
    samples_space_remaining = target_size - len(seeds)
    rng = Random(rng_seed)

    if samples_space_remaining <= 0:
        # Sort for deterministic ordering before shuffling
        sorted_seeds = sorted(list(seeds))
        rng.shuffle(sorted_seeds)
        return sorted_seeds

    # Exclude seeds from the sampling pool. Sorting first for reproducibility.
    negative_samples = sorted(list(full_graph - seeds))

    # Randomly sample the remaining triplets
    negative_sampled_triplets = set(rng.sample(negative_samples, k=samples_space_remaining))
    set_triplets =  seeds.union(negative_sampled_triplets)

    # Convert to list, sort for deterministic initial state, then shuffle
    shuffled_triplets = sorted(list(set_triplets))
    rng.shuffle(shuffled_triplets)
    return shuffled_triplets

def neighborhood_subgraph_sampling(
    full_graph: TripletSet,
    seeds: TripletSet,
    incidence: IncidenceIndex,
    neighbors: NeighborIndex,
    target_size: int,
    max_depth: int = 2,
    rng_seed: int = 0,
    fill_random_if_needed: bool = True,
) -> TripletList:
    """
    Perform neighborhood-based subgraph sampling.

    Args:
        full_graph (TripletSet): The complete set of triplets in the graph.
        seeds (TripletSet): Initial set of triplets to include in the subgraph.
        incidence (IncidenceIndex): Incidence index mapping entities to triplets.
        neighbors (NeighborIndex): Neighbor index mapping entities to neighbors.
        target_size (int): Desired size of the subgraph.
        max_depth (int): Maximum depth for neighborhood expansion.
        rng_seed (int): Random seed for reproducibility.
        fill_random_if_needed (bool): Whether to fill the subgraph randomly if under target size.

    Returns:
        TripletList: Subgraph containing the sampled triplets.
    """
    if target_size <= 0:
        return []

    rng = Random(rng_seed)
    seeds = set(seeds)
    if len(seeds) >= target_size:
        # Sort for deterministic ordering before shuffling
        sorted_seeds = sorted(list(seeds))

        rng.shuffle(sorted_seeds)
        return sorted_seeds

    subgraph = set(seeds)

    # Initialize the frontier with entities from the seeds
    start_nodes = {node for triplet in seeds for node in (triplet[0], triplet[2])}
    visited_nodes = set(start_nodes)
    frontier = set(start_nodes)

    # Perform BFS-like expansion
    for depth in range(max_depth):
        if len(subgraph) >= target_size or not frontier:
            break

        candidate_triplets = []
        next_frontier_nodes = set()

        for node in frontier:
            # Collect incident triplets for the current node
            candidate_triplets.extend(trip for trip in incidence.get(node, []) if trip not in subgraph)

            # Collect neighbors for the next frontier
            next_frontier_nodes.update(nb for nb in neighbors.get(node, set()) if nb not in visited_nodes)

        # Shuffle and add triplets to the subgraph
        if candidate_triplets:
            # sort for reproducibility 
            candidate_triplets = sorted(candidate_triplets)
            rng.shuffle(candidate_triplets)
            subgraph.update(candidate_triplets[:target_size - len(subgraph)])

        visited_nodes.update(next_frontier_nodes)
        frontier = next_frontier_nodes

    # Fill the subgraph randomly if needed
    if fill_random_if_needed and len(subgraph) < target_size:
        remaining = target_size - len(subgraph)
        pool = sorted(list(full_graph - subgraph)) # sort for reproducibility
        if pool:
            subgraph.update(rng.sample(pool, k=min(remaining, len(pool))))

    # Convert to list, sort for deterministic initial state, then shuffle
    shuffled_subgraph = sorted(list(subgraph))
    rng.shuffle(shuffled_subgraph)
    return shuffled_subgraph

def neighborhood_subgraph_sampling_by_node(
    full_graph: TripletSet,
    start_node: EntityId,
    incidence: IncidenceIndex,
    neighbors: NeighborIndex,
    target_size: int,
    max_depth: int = 2,
    rng_seed: int = 0,
    fill_random_if_needed: bool = True,
) -> TripletList:
    """
    Perform neighborhood-based subgraph sampling starting from a single node entity.

    Args:
        full_graph (TripletSet): The complete set of triplets in the graph.
        start_node (EntityId): Initial node entity to seed the subgraph expansion.
        incidence (IncidenceIndex): Incidence index mapping entities to triplets.
        neighbors (NeighborIndex): Neighbor index mapping entities to neighbors.
        target_size (int): Desired size of the subgraph.
        max_depth (int): Maximum depth for neighborhood expansion.
        rng_seed (int): Random seed for reproducibility.
        fill_random_if_needed (bool): Whether to fill the subgraph randomly if under target size.

    Returns:
        TripletList: Subgraph containing the sampled triplets.
    """
    
    if target_size <= 0:
        return []

    rng = Random(rng_seed)
    subgraph = set()

    visited_nodes = {start_node}
    frontier = {start_node}

    # depth = 0 means "start_node layer"
    for depth in range(max_depth + 1):
        if len(subgraph) >= target_size or not frontier:
            break

        candidate_triplets = []
        next_frontier = set()

        # gather candidate edges from this layer
        for node in frontier:
            for tr in incidence.get(node, []):
                if tr not in subgraph:
                    candidate_triplets.append(tr)

        # capped randomized; to prevent node domination (one high degree node) ... need k_neighbors
        # for node in frontier:
        #     nb_list = [nb for nb in neighbors.get(node, set()) if nb not in visited_nodes]
        #     nb_list.sort()
        #     rng.shuffle(nb_list)

        #     for nb in nb_list[:k_neighbors]:
        #         next_frontier.add(nb)

        # sample edges from candidates
        if candidate_triplets:
            candidate_triplets = sorted(candidate_triplets)  # deterministic base
            rng.shuffle(candidate_triplets)
            need = target_size - len(subgraph)
            subgraph.update(candidate_triplets[:need])

        # prepare next layer (unless we've hit max depth)
        if depth == max_depth:
            break

        for node in frontier:
            for nb in neighbors.get(node, set()):
                if nb not in visited_nodes:
                    next_frontier.add(nb)

        visited_nodes.update(next_frontier)
        frontier = next_frontier

    # optional fill from anywhere if not max size
    if fill_random_if_needed and len(subgraph) < target_size:
        remaining = target_size - len(subgraph)
        pool = sorted(list(full_graph - subgraph))
        if pool:
            subgraph.update(rng.sample(pool, k=min(remaining, len(pool))))

    sorted_subgraph = sorted(list(subgraph))
    rng.shuffle(sorted_subgraph)
    return sorted_subgraph

def random_subgraph_sampling_by_node(
    full_graph: TripletSet,
    start_node: EntityId,
    target_size: int,
    rng_seed: int = 42,
) -> TripletList:
    """
    Perform random subgraph sampling from single node entity over the entire graph. 

    Args:
        full_graph (TripletSet): The complete set of triplets in the graph.
        start_node (EntityId): Initial node entity.
        target_size (int): Desired size of the subgraph.
        rng_seed (int): Random seed for reproducibility.

    Returns:
        TripletList: Subgraph containing the sampled triplets.
    """
    if target_size <= 0:
        return []
    
    rng = Random(rng_seed)

    random_samples = set(rng.sample(sorted(full_graph), k=target_size))

    shuffled_samples = sorted(list(random_samples))
    rng.shuffle(shuffled_samples)

    return shuffled_samples

def generate_multi_answer_paths_from_source(
    source_entity: EntityId,
    rel_list: RelationChain,
    relation_index: RelationIndex,
    bidirectional: bool = False,
    directions: Optional[list[str]] = None,
) -> PathList:
    """
    Generate continuous paths that start from the same source entity, follow the same
    relation sequence, and collectively yield multiple distinct final answers.

    Args:
        source_entity (EntityId): The entity to start the path from.
        rel_list (RelationChain): A list of relations that defines the required path pattern.
        relation_index (RelationIndex): A nested dictionary for quick
            lookup of triplets by relation and head entity.

    Returns:
        PathList: A list of continuous paths that begin at the given source entity
            and produce at least two distinct answers for the same relation sequence.
    """
    if not rel_list:
        return []

    if directions is not None and (
        len(directions) != len(rel_list) or any(d not in {"->", "<-"} for d in directions)
    ):
        raise ValueError("Directions must align with the relation chain.")

    candidate_paths: PathList = []

    def dfs(step_idx: int, current_entity: EntityId, current_path: Path) -> None:
        if step_idx == len(rel_list):
            candidate_paths.append(list(current_path))
            return

        next_relation = rel_list[step_idx]
        next_triplets = relation_index.get(next_relation, {}).get(current_entity, [])

        for triplet in next_triplets:
            if directions is not None and current_entity != triplet[0 if directions[step_idx] == "->" else 2]:
                continue
            current_path.append(triplet)
            dfs(step_idx + 1, action_destination(current_entity, triplet, bidirectional), current_path)
            current_path.pop()

    dfs(0, source_entity, [])

    return candidate_paths