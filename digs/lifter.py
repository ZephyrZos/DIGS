"""Per-Gaussian semantic state and the tempered Dirichlet update.

Every Gaussian i keeps a row H[i] of accumulated evidence over instance IDs.
After each frame only the top-M entries of H[i] are kept, and their normalised
values form the label distribution used by the late-argmax renderer.
"""

import torch
from torch import Tensor

# Upper bound on the number of instance ID columns in H.
K_MAX_CAP = 1024


class SemanticLifter:
    """Hit accumulator H, top-M label distribution and instance ID registry.

    Args:
        num_gaussians: Number of Gaussians in the (frozen) scene.
        k_init: Initial number of ID columns. The registry first recycles unused
            columns and only then doubles its size, up to K_MAX_CAP.
        tau: Dirichlet prior strength of the tempered update.
        top_m: Number of labels kept per Gaussian.
        zombie_miss_threshold: Instances missed more often than this may be
            recycled once the registry is full.
    """

    def __init__(self, num_gaussians: int, k_init: int = 256, tau: float = 5.0,
                 top_m: int = 3, zombie_miss_threshold: int = 30,
                 device: str = "cuda"):
        self.K_max = k_init
        self.tau = tau
        self.top_m = top_m
        self.zombie_miss_threshold = zombie_miss_threshold
        self.device = device
        self.max_global_id = 0  # 0 is reserved for "unassigned"

        n = num_gaussians
        self.H = torch.zeros((n, k_init), dtype=torch.float32, device=device)
        self.instance_ids = torch.zeros(n, dtype=torch.int32, device=device)
        self.sem_label_ids = torch.zeros((n, top_m), dtype=torch.int32, device=device)
        self.sem_label_probs = torch.zeros((n, top_m), dtype=torch.float32, device=device)

        # Per-instance lifecycle counters, aligned with the columns of H.
        self.match_count = torch.zeros(k_init, dtype=torch.int32, device=device)
        self.miss_count = torch.zeros(k_init, dtype=torch.int32, device=device)

        # Row sums of H cached at the last refresh (evidence S_i in the update).
        self._row_sum = None

    @property
    def num_gaussians(self) -> int:
        return self.H.shape[0]

    # ------------------------------------------------------------------
    # Voting
    # ------------------------------------------------------------------

    def scatter_vote(self, topk_ids: Tensor, topk_weights: Tensor,
                     label_map: Tensor) -> None:
        """Accumulate one frame of pixel labels into H.

        Each Gaussian receives eta_i * w for every pixel it contributes to, where
        w is its alpha-blending weight and eta_i = tau / (S_i + W_i + tau), with
        S_i the accumulated evidence and W_i the total weight in this frame. The
        evidence injected by one frame is therefore bounded by tau.

        Args:
            topk_ids: [H, W, K] int32 Gaussian indices per pixel, -1 if empty.
            topk_weights: [H, W, K] float32 blending weights.
            label_map: [H, W] int32 global instance ID per pixel, -1 if none.
        """
        flat_gids = topk_ids.reshape(-1)
        flat_weights = topk_weights.reshape(-1)
        flat_labels = label_map.unsqueeze(-1).expand_as(topk_ids).reshape(-1)

        valid = (flat_gids >= 0) & (flat_labels >= 0) & (flat_labels < self.K_max)
        gids = flat_gids[valid].long()
        weights = flat_weights[valid]
        labels = flat_labels[valid].long()
        if gids.numel() == 0:
            return

        frame_weight = torch.zeros(self.H.shape[0], dtype=torch.float32, device=self.H.device)
        frame_weight.scatter_add_(0, gids, weights)

        evidence = self._row_sum
        if evidence is None or evidence.shape[0] != self.H.shape[0]:
            evidence = self.H.sum(dim=1)

        eta = self.tau / (evidence[gids] + frame_weight[gids] + self.tau)
        self.H.view(-1).scatter_add_(0, gids * self.K_max + labels, weights * eta)

    def decay(self, alpha: float, visible_mask: Tensor) -> None:
        """Multiply the evidence of visible Gaussians by alpha."""
        self.H[visible_mask] *= alpha

    def refresh(self) -> None:
        """Update hard labels and the top-M distribution, then sparsify H."""
        sums = self.H.sum(dim=1)
        has_votes = sums > 0
        self._row_sum = sums

        self.instance_ids[has_votes] = self.H[has_votes].argmax(dim=1).int()
        self.instance_ids[~has_votes] = 0

        m = min(self.top_m, self.K_max)
        vals, ids = self.H.topk(m, dim=1)
        self.sem_label_ids = ids.int()
        self.sem_label_probs = vals / (vals.sum(dim=1, keepdim=True) + 1e-8)

        prune = torch.ones_like(self.H, dtype=torch.bool)
        prune.scatter_(1, ids.long(), False)
        self.H[prune] = 0

    # ------------------------------------------------------------------
    # Instance lifecycle
    # ------------------------------------------------------------------

    def update_stability(self, matched_ids: set, visible_ids: set) -> None:
        """Count a match for matched instances and a miss for visible but unmatched ones."""
        for inst_id in visible_ids:
            if inst_id <= 0 or inst_id >= self.match_count.shape[0]:
                continue
            if inst_id in matched_ids:
                self.match_count[inst_id] += 1
                self.miss_count[inst_id] = 0
            else:
                self.miss_count[inst_id] += 1

    def stability(self, inst_id: int):
        """Return (match_count, miss_count) of an instance."""
        if inst_id >= self.match_count.shape[0]:
            return 0, 0
        return self.match_count[inst_id].item(), self.miss_count[inst_id].item()

    def allocate_new_id(self) -> int:
        """Return a free instance ID (column of H).

        Order of preference: a never-used column, a recycled column, a new
        column after growing H, and finally the active instance with the
        fewest Gaussians.
        """
        next_id = self.max_global_id + 1
        if next_id < self.K_max:
            self.max_global_id = next_id
            return next_id

        recycled = self._recycle_unused_id()
        if recycled >= 0:
            return recycled

        if self.K_max < K_MAX_CAP:
            self._grow(next_id)
            if next_id < self.K_max:
                self.max_global_id = next_id
                return next_id

        if self.num_gaussians > 0:
            ids, counts = self.instance_ids.unique(return_counts=True)
            nonzero = ids > 0
            if nonzero.any():
                ids, counts = ids[nonzero], counts[nonzero]
                victim = ids[counts.argmin()].item()
                self.H[:, victim] = 0
                self.instance_ids[self.instance_ids == victim] = 0
                return victim
        return 1

    def _grow(self, required_id: int) -> None:
        if required_id < self.K_max:
            return
        new_k = min(max(self.K_max * 2, required_id + 1), K_MAX_CAP)
        if new_k <= self.K_max:
            return
        extra = new_k - self.K_max
        if self.H.shape[0] > 0:
            self.H = torch.cat([
                self.H,
                torch.zeros((self.H.shape[0], extra), dtype=torch.float32, device=self.device),
            ], dim=1)
        self.match_count = torch.cat([
            self.match_count, torch.zeros(extra, dtype=torch.int32, device=self.device)])
        self.miss_count = torch.cat([
            self.miss_count, torch.zeros(extra, dtype=torch.int32, device=self.device)])
        self.K_max = new_k

    def _recycle_unused_id(self) -> int:
        """Free a column that no Gaussian holds, or else a long-missed instance."""
        if self.num_gaussians == 0:
            return -1

        active_ids = set(self.instance_ids.unique().cpu().tolist())

        # Columns held by no Gaussian, weakest evidence first.
        col_sums = self.H[:, 1:].sum(dim=0)
        for idx in col_sums.argsort().cpu().tolist():
            col_id = idx + 1
            if col_id not in active_ids:
                self.H[:, col_id] = 0
                self.match_count[col_id] = 0
                self.miss_count[col_id] = 0
                return col_id

        # Active instances that kept being missed.
        best, best_miss = -1, -1
        for col_id in range(1, min(self.max_global_id + 1, self.K_max)):
            if col_id not in active_ids:
                continue
            miss = self.miss_count[col_id].item()
            if miss > self.zombie_miss_threshold and miss > best_miss:
                best, best_miss = col_id, miss
        if best >= 0:
            self.H[:, best] = 0
            self.instance_ids[self.instance_ids == best] = 0
            self.match_count[best] = 0
            self.miss_count[best] = 0
            return best
        return -1
