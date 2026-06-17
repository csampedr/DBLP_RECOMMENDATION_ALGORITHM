import os
import random
import warnings
from abc import ABC, abstractmethod
from collections import defaultdict
from itertools import combinations_with_replacement
from typing import Optional, List, Dict, Any, Union, Set, Tuple

# Third-party libraries
import gensim
import networkx as nx
import numpy as np
from gensim.models import KeyedVectors
from joblib import Parallel, delayed
from tqdm.auto import tqdm


def parallel_generate_walks(
        d_graph: Dict[Any, Dict[str, Any]],
        global_walk_length: int,
        num_rounds: int,
        cpu_num: int,
        sampling_strategy: Optional[Dict[Any, Dict[str, Union[int, float]]]] = None,
        num_walks_key: str = 'num_walks',
        walk_length_key: str = 'walk_length',
        neighbors_key: str = 'neighbors',
        probabilities_key: str = 'probabilities',
        first_travel_key: str = 'first_travel_key',
        quiet: bool = False
) -> List[List[str]]:
    """
    Generates biased random walks in parallel for a subset of the total walks.

    :param d_graph: The precomputed graph dictionary containing neighbors and probabilities.
    :param global_walk_length: The default length of each walk.
    :param num_rounds: The number of times this worker should iterate over the starting nodes.
    :param cpu_num: Identifier for the current CPU worker (for progress bar).
    :param sampling_strategy: Dictionary of node-specific overrides for walk parameters.
    :param quiet: If True, suppress the tqdm progress bar.
    :return: List of walks. Each walk is a list of node IDs (as strings).
    """

    walks: List[List[str]] = []

    # Initialize for safe access
    if sampling_strategy is None:
        sampling_strategy = {}

    nodes = list(d_graph.keys())

    # Calculate the total number of individual walks this worker will attempt to generate
    total_walks_to_generate = len(nodes) * num_rounds

    # Setup progress bar
    pbar = None
    if not quiet:
        pbar = tqdm(total=total_walks_to_generate, desc=f'Generating walks (CPU: {cpu_num})', leave=False)

    for n_round in range(num_rounds):

        # In each round, shuffle the starting nodes to randomize walk order across the graph
        random.shuffle(nodes)

        for source in nodes:

            # Check if the node's specific 'num_walks' limit has been met in this round (n_round is 0-indexed)
            max_walks_for_source = sampling_strategy.get(source, {}).get(num_walks_key, num_rounds)
            if max_walks_for_source <= n_round:
                if pbar:
                    pbar.update(1)  # Still count this node as processed in this round
                continue

            # Get node-specific walk length
            walk_length = sampling_strategy.get(source, {}).get(walk_length_key, global_walk_length)

            # Generate Walk
            walk = [source]
            current_node = source

            while len(walk) < walk_length:

                # Check for dead end and fetch neighbor/probability lists
                node_data = d_graph.get(current_node)
                if not node_data:
                    break

                walk_options = node_data.get(neighbors_key)

                # Skip dead end nodes (neighbors_key might be an empty list or None)
                if not walk_options:
                    break

                if len(walk) == 1:
                    # First step: use first_travel probabilities
                    probabilities = node_data[first_travel_key]
                else:
                    # Subsequent steps: use biased transition probabilities (requires previous node)
                    previous_node = walk[-2]
                    # The dictionary node_data[probabilities_key] is keyed by the previous node.
                    # Use .get() with a default empty list/array for robustness
                    probabilities = node_data.get(probabilities_key, {}).get(previous_node)

                    if probabilities is None:
                        # Should not happen if precomputation is correct, but safe fallback
                        warnings.warn(
                            f"Missing transition probabilities from {previous_node} to {current_node}'s neighbors. Stopping walk.")
                        break

                # Select the next node based on the computed probabilities/weights
                # 'walk_options' contains the actual neighbor IDs
                try:
                    next_node = random.choices(walk_options, weights=probabilities)[0]
                except ValueError:
                    # Occurs if probabilities don't sum to 1 or if list is empty (which should be caught above)
                    warnings.warn(f"ValueError during random.choices at node {current_node}. Stopping walk.")
                    break

                walk.append(next_node)
                current_node = next_node

            # Convert all node IDs in the walk to strings for consistency (required by Gensim)
            walks.append(list(map(str, walk)))

            if pbar:
                pbar.update(1)

    if pbar:
        pbar.close()

    return walks


class Node2Vec:
    """
    Implements the Node2Vec algorithm for learning node embeddings in a graph.
    Precomputes transition probabilities and generates random walks in parallel.
    """

    FIRST_TRAVEL_KEY = 'first_travel_key'
    PROBABILITIES_KEY = 'probabilities'
    NEIGHBORS_KEY = 'neighbors'

    # Sampling strategy keys
    WEIGHT_KEY = 'weight'
    NUM_WALKS_KEY = 'num_walks'
    WALK_LENGTH_KEY = 'walk_length'
    P_KEY = 'p'
    Q_KEY = 'q'

    def __init__(self,
                 graph: nx.Graph,
                 dimensions: int = 128,
                 walk_length: int = 80,
                 num_walks: int = 10,
                 p: float = 1.0,
                 q: float = 1.0,
                 weight_key: str = 'weight',
                 workers: int = 1,
                 sampling_strategy: Optional[Dict[Any, Dict[str, Union[int, float]]]] = None,
                 quiet: bool = False,
                 temp_folder: Optional[str] = None,
                 seed: Optional[int] = None):
        """
        Initializes the Node2Vec object, precomputes walking probabilities, and generates the walks.
        """

        self.graph = graph
        self.dimensions = dimensions
        self.walk_length = walk_length
        self.num_walks = num_walks
        self.p = p
        self.q = q
        self.weight_key = weight_key
        self.workers = workers
        self.quiet = quiet

        # Ensure sampling_strategy is always a dictionary
        self.sampling_strategy: Dict[
            Any, Dict[str, Union[int, float]]] = sampling_strategy if sampling_strategy is not None else {}
        self.d_graph: defaultdict[Any, Dict[str, Any]] = defaultdict(dict)
        self.walks: List[List[str]] = []

        self.temp_folder: Optional[str] = None
        self.require: Optional[str] = None

        if temp_folder:
            if not os.path.isdir(temp_folder):
                raise NotADirectoryError(f"temp_folder does not exist or is not a directory. ({temp_folder})")

            self.temp_folder = temp_folder
            self.require = "sharedmem"

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self._precompute_probabilities()
        self.walks = self._generate_walks()

    def _get_node_params(self, node: Any, param_key: str, default_value: Union[int, float]) -> Union[int, float]:
        """Safely retrieve node-specific parameters (P, Q, num_walks, walk_length) or return the global default."""
        return float(self.sampling_strategy.get(node, {}).get(param_key, default_value))

    def _get_edge_weight(self, u: Any, v: Any) -> float:
        """
        Safely retrieve the edge weight between nodes u and v.
        Handles both simple and multigraphs.
        """
        try:
            edge_data = self.graph[u][v]

            # Check if it's a multiedge (keys are integers, e.g., {0: {...}, 1: {...}})
            # This is a common pattern in NetworkX MultiGraph/MultiDiGraph
            if isinstance(edge_data, dict) and all(isinstance(k, int) for k in edge_data.keys()):
                # For multigraphs, we take the weight of the first edge (key 0)
                # Fallback to 1.0 if the key 0 is missing or weight_key is missing
                weight = edge_data.get(0, {}).get(self.weight_key, 1.0)
            else:
                # Simple graph
                weight = edge_data.get(self.weight_key, 1.0)

        except KeyError:
            # Edge (u, v) does not exist 
            weight = 0.0

        return float(weight)

    def _precompute_probabilities(self):
        """
        Precomputes transition probabilities for each node, storing NumPy arrays for fast access 
        during walk generation.
        """

        d_graph = self.d_graph
        nodes_generator = self.graph.nodes() if self.quiet \
            else tqdm(self.graph.nodes(), desc='Computing transition probabilities')

        for source in nodes_generator:
            neighbors_of_source: List[Any] = list(self.graph.neighbors(source))

            # Convert the neighbor list to a set for O(1) membership checking
            neighbors_of_source_set: Set[Any] = set(neighbors_of_source)

            d_graph[source][self.NEIGHBORS_KEY] = neighbors_of_source

            # First travel weights (SOURCE -> Neighbor)
            if neighbors_of_source:
                first_travel_weights = np.array([
                    self._get_edge_weight(source, destination) for destination in neighbors_of_source
                ], dtype=np.float32)

                # Normalize. Fallback to uniform distribution if sum is zero.
                sum_weights = first_travel_weights.sum()
                if sum_weights > 0:
                    d_graph[source][self.FIRST_TRAVEL_KEY] = first_travel_weights / sum_weights
                else:
                    d_graph[source][self.FIRST_TRAVEL_KEY] = np.ones_like(first_travel_weights, dtype=np.float32) / len(
                        first_travel_weights)
            else:
                d_graph[source][self.FIRST_TRAVEL_KEY] = np.array([], dtype=np.float32)

            # Second order transition probabilities
            # Precompute T -> X probabilities for every neighbor (T) given previous node (Source)
            for current_node in neighbors_of_source:

                # Ensure the probabilities dictionary exists for the current node
                if self.PROBABILITIES_KEY not in d_graph[current_node]:
                    d_graph[current_node][self.PROBABILITIES_KEY] = dict()

                neighbors_of_current = list(self.graph.neighbors(current_node))
                d_graph[current_node][self.NEIGHBORS_KEY] = neighbors_of_current

                if not neighbors_of_current:
                    continue

                # Retrieve node-specific P and Q (or use global defaults)
                p = self._get_node_params(current_node, self.P_KEY, self.p)
                q = self._get_node_params(current_node, self.Q_KEY, self.q)

                unnormalized_weights = []

                for destination in neighbors_of_current:
                    weight = self._get_edge_weight(current_node, destination)

                    # Determine the bias factor (1/p, 1, or 1/q)
                    if destination == source:
                        # Case 1: Backwards (d=0) -> weight * 1/p
                        ss_weight = weight * (1.0 / p)
                    elif destination in neighbors_of_source_set:  # O(1) lookup
                        # Case 2: In-between (d=1) -> weight * 1
                        ss_weight = weight
                    else:
                        # Case 3: Outwards (d=2) -> weight * 1/q
                        ss_weight = weight * (1.0 / q)

                    unnormalized_weights.append(ss_weight)

                unnormalized_weights_arr = np.array(unnormalized_weights, dtype=np.float32)

                # Normalize and store the transition probabilities, keyed by the previous node (source)
                sum_weights = unnormalized_weights_arr.sum()
                if sum_weights > 0:
                    d_graph[current_node][self.PROBABILITIES_KEY][
                        source] = unnormalized_weights_arr / sum_weights
                else:
                    # Fallback: Equal probability if sum is zero
                    d_graph[current_node][self.PROBABILITIES_KEY][
                        source] = np.ones_like(unnormalized_weights_arr, dtype=np.float32) / len(
                        unnormalized_weights_arr)

    def _generate_walks(self) -> List[List[str]]:
        """
        Generates the random walks which will be used as the skip-gram input.
        Uses joblib for parallel execution.
        :return: List of walks. Each walk is a list of node IDs (as strings).
        """

        def flatten(list_of_lists: List[List[List[Any]]]) -> List[List[Any]]:
            """Flattens a list of lists of lists into a single list of lists."""
            return [item for sublist in list_of_lists for item in sublist]

        # Split the total number of walks across workers
        num_walks_lists = np.array_split(range(self.num_walks), self.workers)

        walk_results = Parallel(n_jobs=self.workers, temp_folder=self.temp_folder,
                                require=self.require)(
            delayed(parallel_generate_walks)(
                self.d_graph,
                self.walk_length,
                len(num_walks),  # num_rounds for the worker
                idx,  # cpu_num for the worker
                self.sampling_strategy,
                self.NUM_WALKS_KEY,
                self.WALK_LENGTH_KEY,
                self.NEIGHBORS_KEY,
                self.PROBABILITIES_KEY,
                self.FIRST_TRAVEL_KEY,
                self.quiet
            ) for idx, num_walks in enumerate(num_walks_lists, 1)
        )

        walks = flatten(walk_results)

        return walks

    def fit(self, **skip_gram_params) -> gensim.models.Word2Vec:
        """
        Creates the embeddings using gensim's Word2Vec.
        
        :param skip_gram_params: Parameters for gensim.models.Word2Vec. 
        :type skip_gram_params: dict
        :return: A trained gensim Word2Vec model.
        """

        if 'workers' not in skip_gram_params:
            skip_gram_params['workers'] = self.workers

        # Node2Vec dimensions are passed as vector_size (modern Gensim API)
        size_key = 'vector_size'
        if size_key not in skip_gram_params:
            skip_gram_params[size_key] = self.dimensions

        # Node2Vec is an instantiation of Skip-Gram (sg=1)
        if 'sg' not in skip_gram_params:
            skip_gram_params['sg'] = 1

        return gensim.models.Word2Vec(self.walks, **skip_gram_params)


class EdgeEmbedder(ABC):
    """
    Abstract Base Class for generating edge embeddings from node embeddings.
    Handles Gensim compatibility for KeyedVectors attribute names.
    """

    def __init__(self, keyed_vectors: KeyedVectors, quiet: bool = False):
        """
        Initializes the embedder with node KeyedVectors.

        :param keyed_vectors: KeyedVectors containing node embeddings.
        :param quiet: If True, suppresses the tqdm progress bar.
        """
        self.kv: KeyedVectors = keyed_vectors
        self.quiet: bool = quiet

    def _get_vocab(self) -> List[Any]:
        """Utility to get the correct vocabulary list based on Gensim version."""
        return getattr(self.kv, 'index_to_key', getattr(self.kv, 'index2word', []))

    @abstractmethod
    def _embed(self, edge: Tuple[Any, Any]) -> np.ndarray:
        """
        Abstract method for implementing the specific edge embedding strategy.

        :param edge: A tuple of two node identifiers (u, v).
        :return: The calculated edge embedding as a NumPy array.
        """
        pass

    def __getitem__(self, edge: Tuple[Any, Any]) -> np.ndarray:
        """Retrieves the embedding for a single edge (u, v)."""
        if not isinstance(edge, tuple) or len(edge) != 2:
            raise ValueError('Edge must be a tuple of two nodes (u, v).')

        u, v = edge
        vocab = self._get_vocab()

        # Gensim's KV objects allow direct lookup, which is generally more robust
        # than checking the vocab list first, but checking is good for custom error messages.
        if str(u) not in self.kv.key_to_index:
            raise KeyError(f'Node "{u}" does not exist in the KeyedVectors vocabulary.')

        if str(v) not in self.kv.key_to_index:
            raise KeyError(f'Node "{v}" does not exist in the KeyedVectors vocabulary.')

        return self._embed(edge)

    def as_keyed_vectors(self) -> KeyedVectors:
        """
        Generates a new KeyedVectors instance containing embeddings for all possible edges 
        (combinations with replacement).
        
        :return: Edge embeddings as a KeyedVectors instance.
        """

        vocab: List[Any] = self._get_vocab()
        vocab_size: int = len(vocab)

        # Calculate combinations with replacement: n * (n + 1) / 2
        total_size: int = (vocab_size * (vocab_size + 1)) // 2

        edge_generator = combinations_with_replacement(vocab, r=2)

        if not self.quiet:
            edge_generator = tqdm(edge_generator, desc='Generating edge features', total=total_size)

        # Generate features
        tokens: List[str] = []
        features: List[np.ndarray] = []
        for u, v in edge_generator:
            # Store the edge as a sorted tuple string, e.g., "('node_a', 'node_b')"
            # This ensures (a, b) and (b, a) result in the same key, important for undirected graph link prediction.
            token = str(tuple(sorted((u, v), key=str)))
            embedding = self._embed((u, v))

            tokens.append(token)
            features.append(embedding)

        # Build KV instance
        edge_kv = KeyedVectors(vector_size=self.kv.vector_size)
        features_array = np.vstack(features)

        # Add_vectors
        edge_kv.add_vectors(keys=tokens, weights=features_array)

        return edge_kv


class AverageEmbedder(EdgeEmbedder):
    """
    Calculates the edge embedding as the element-wise average of the two node embeddings.
    """

    def _embed(self, edge: Tuple[Any, Any]) -> np.ndarray:
        return (self.kv[str(edge[0])] + self.kv[str(edge[1])]) / 2


class HadamardEmbedder(EdgeEmbedder):
    """
    Calculates the edge embedding as the element-wise Hadamard product (multiplication) of the two node embeddings.
    """

    def _embed(self, edge: Tuple[Any, Any]) -> np.ndarray:
        return self.kv[str(edge[0])] * self.kv[str(edge[1])]


class WeightedL1Embedder(EdgeEmbedder):
    """
    Calculates the edge embedding as the element-wise absolute difference of the two node embeddings.
    """

    def _embed(self, edge: Tuple[Any, Any]) -> np.ndarray:
        return np.abs(self.kv[str(edge[0])] - self.kv[str(edge[1])])


class WeightedL2Embedder(EdgeEmbedder):
    """
    Calculates the edge embedding as the element-wise squared difference of the two node embeddings.
    """

    def _embed(self, edge: Tuple[Any, Any]) -> np.ndarray:
        return (self.kv[str(edge[0])] - self.kv[str(edge[1])]) ** 2
