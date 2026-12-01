"""Pure domain sparse Personalized PageRank solver inspired by HippoRAG 2."""

from collections.abc import Callable, Sequence

from traffic_law_qa.domain.exceptions import ValidationError


class PersonalizedPageRank:
    """Executes sparse power-iteration Personalized PageRank over statutory provisions."""

    def __init__(self, damping: float = 0.22, iterations: int = 6) -> None:
        if not 0.0 < damping < 1.0 or iterations < 1:
            raise ValidationError("Invalid PageRank damping or iteration parameters")
        self._damping = damping
        self._iterations = iterations

    def propagate(
        self,
        seed_scores: dict[str, float],
        neighbors_fn: Callable[[str], Sequence[tuple[str, float]]],
    ) -> dict[str, float]:
        """Propagate normalized seed relevance across weighted legal citation edges."""
        positive = {cid: max(0.0, score) for cid, score in seed_scores.items() if score > 0.0}
        total_seed = sum(positive.values())
        if total_seed <= 1e-12:
            return {}

        teleport = {cid: val / total_seed for cid, val in positive.items()}
        frontier = set(teleport.keys())
        adj: dict[str, list[tuple[str, float]]] = {}

        # Discover 2-hop neighborhood around seed provisions (bounded sub-millisecond graph)
        current_wave = set(frontier)
        for _ in range(2):
            next_wave: set[str] = set()
            for node in current_wave:
                if node in adj:
                    continue
                raw_edges = [(dst, w) for dst, w in neighbors_fn(node) if w > 0.0 and dst != node]
                weight_sum = sum(w for _, w in raw_edges)
                if weight_sum > 0.0:
                    normalized = [(dst, w / weight_sum) for dst, w in raw_edges]
                    adj[node] = normalized
                    for dst, _ in normalized:
                        if dst not in frontier:
                            next_wave.add(dst)
                            frontier.add(dst)
                else:
                    adj[node] = []
            current_wave = next_wave

        ranks = dict(teleport)
        keep_prob = 1.0 - self._damping
        for _ in range(self._iterations):
            nxt: dict[str, float] = {cid: keep_prob * prob for cid, prob in teleport.items()}
            dangling_mass = 0.0
            for node, mass in ranks.items():
                if mass <= 1e-12:
                    continue
                edges = adj.get(node)
                if not edges:
                    dangling_mass += mass
                    continue
                spread = self._damping * mass
                for dst, norm_w in edges:
                    nxt[dst] = nxt.get(dst, 0.0) + spread * norm_w
            if dangling_mass > 0.0:
                extra = self._damping * dangling_mass
                for cid, t_prob in teleport.items():
                    nxt[cid] = nxt.get(cid, 0.0) + extra * t_prob
            ranks = nxt

        return ranks
