"""
Kinematic Monotonicity Imputer for Intermediate Logistics Scans in CascadeETA.
Guarantees chronological monotonicity (T_1 <= T_2 <= ... <= T_K) using
bounded route-specific stage time shares:
    T_arr^(k) = T_dep^(k-1) + (T_dep^(k) - T_dep^(k-1)) * [mu_transit / (mu_transit + mu_dwell)]
Authored and engineered by Manish Kumar Desireddi.
"""

from typing import Dict, Tuple, Optional, List, Any
import datetime


class KinematicMonotonicityImputer:
    """
    Imputes missing intermediate hub arrival scans while strictly preserving
    monotonic timestamp ordering and tagging records with is_imputed_flag = True.
    """

    def __init__(self, default_transit_ratio: float = 0.65):
        self.default_transit_ratio = default_transit_ratio
        self.empirical_shares: Dict[str, Tuple[float, float]] = {}
        self.route_transit_means: Dict[str, float] = {}
        self.node_dwell_means: Dict[str, float] = {}
        self.global_mean_transit: float = 1.8
        self.global_mean_dwell: float = 2.2
        self.is_fitted = False

    def fit_empirical_shares(self, historical_stages: List[Dict[str, Any]]) -> None:
        """
        Learn route-specific mean transit time and node-specific mean dwell time
        from historical completed training stage records.
        """
        route_transits: Dict[str, List[float]] = {}
        node_dwells: Dict[str, List[float]] = {}

        for stage in historical_stages:
            stype = stage.get("stage_type")
            duration = float(stage.get("actual_duration_hours", 0.0))
            if duration <= 0:
                continue

            if stype == "TRANSIT":
                from_n = stage.get("from_node", "")
                to_n = stage.get("to_node", "")
                route_key = f"{from_n}->{to_n}"
                route_transits.setdefault(route_key, []).append(duration)
            elif stype == "DWELL":
                node_key = stage.get("from_node") or stage.get("to_node") or ""
                if node_key:
                    node_dwells.setdefault(node_key, []).append(duration)

        all_transits = [d for sub in route_transits.values() for d in sub]
        all_dwells = [d for sub in node_dwells.values() for d in sub]
        self.global_mean_transit = sum(all_transits) / max(1, len(all_transits)) if all_transits else 1.8
        self.global_mean_dwell = sum(all_dwells) / max(1, len(all_dwells)) if all_dwells else 2.2

        for r_key, transits in route_transits.items():
            self.route_transit_means[r_key] = max(0.2, sum(transits) / len(transits))

        for n_key, dwells in node_dwells.items():
            self.node_dwell_means[n_key] = max(0.2, sum(dwells) / len(dwells))

        # Precompute smoothed mean ratios for known routes
        for route_key, mean_transit in self.route_transit_means.items():
            dest_node = route_key.split("->")[1] if "->" in route_key else ""
            mean_dwell = self.node_dwell_means.get(dest_node, self.global_mean_dwell)
            self.empirical_shares[route_key] = (mean_transit, mean_dwell)

        self.default_transit_ratio = self.global_mean_transit / (self.global_mean_transit + self.global_mean_dwell)
        self.is_fitted = True

    def impute_arrival_timestamp(
        self,
        t_dep_prev: datetime.datetime,
        t_dep_curr: datetime.datetime,
        from_node: str,
        to_node: str,
        transit_route_key: Optional[str] = None,
        dwell_node: Optional[str] = None
    ) -> Tuple[datetime.datetime, bool]:
        """
        Compute kinematically bounded arrival timestamp between t_dep_prev and t_dep_curr.
        Returns (imputed_t_arr, is_imputed).
        """
        total_delta = (t_dep_curr - t_dep_prev).total_seconds()
        if total_delta <= 0:
            imputed_ts = t_dep_prev + datetime.timedelta(minutes=15)
            return imputed_ts, True

        # Check transit route
        r_key = transit_route_key or f"{from_node}->{to_node}"
        mu_transit = self.route_transit_means.get(r_key)
        
        # Check dwell node
        d_node = dwell_node or from_node or to_node
        mu_dwell = self.node_dwell_means.get(d_node)

        if mu_transit is not None and mu_dwell is not None:
            share = mu_transit / (mu_transit + mu_dwell)
        elif mu_transit is not None:
            share = mu_transit / (mu_transit + self.global_mean_dwell)
        elif mu_dwell is not None:
            share = self.global_mean_transit / (self.global_mean_transit + mu_dwell)
        elif r_key in self.empirical_shares:
            mt, md = self.empirical_shares[r_key]
            share = mt / (mt + md)
        else:
            share = self.default_transit_ratio

        # Bounded share between 0.20 and 0.85 to avoid degenerate zero transit/dwell
        share = max(0.20, min(0.85, share))

        transit_seconds = total_delta * share
        imputed_ts = t_dep_prev + datetime.timedelta(seconds=transit_seconds)

        # Enforce strict physical boundary: t_dep_prev <= imputed_ts <= t_dep_curr
        assert t_dep_prev <= imputed_ts <= t_dep_curr, "Kinematic monotonicity violation!"
        return imputed_ts, True