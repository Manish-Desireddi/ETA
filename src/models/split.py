"""
Strict Out-of-Time Chronological Data Splitting & Autocorrelation Validation.
Partitions shipments strictly chronologically (80% Train, 20% Test)
based on Origin Scheduled Departure Timestamp.
Authored and engineered by Manish Kumar Desireddi.
"""

from typing import Tuple, Dict
import numpy as np
import polars as pl

from src.data.features import FeatureExtractor


def create_out_of_time_split(
    df: pl.DataFrame,
    train_ratio: float = 0.80
) -> Tuple[pl.DataFrame, pl.DataFrame, Dict[str, float]]:
    """
    Partitions dataset by sorting unique shipments chronologically by scheduled_departure_ts.
    Guarantees no future journey data leaks into training.
    Also computes dynamic stage-to-stage delay autocorrelations.
    """
    # Get distinct shipments with their departure timestamps
    shipments_order = (
        df.select(["shipment_id", "scheduled_departure_ts"])
        .unique()
        .sort("scheduled_departure_ts")
    )
    
    n_total = len(shipments_order)
    n_train = int(n_total * train_ratio)

    train_ids = set(shipments_order.slice(0, n_train)["shipment_id"].to_list())
    test_ids = set(shipments_order.slice(n_train, n_total - n_train)["shipment_id"].to_list())

    train_df = df.filter(pl.col("shipment_id").is_in(train_ids))
    test_df = df.filter(pl.col("shipment_id").is_in(test_ids))

    # Compute stage-to-stage autocorrelation on training set dynamically
    autocorr = {}
    stage_seqs = sorted(train_df["target_stage_seq"].unique().to_list())
    for k in stage_seqs[1:]:
        prev_stages = train_df.filter(pl.col("target_stage_seq") == k - 1).sort("shipment_id")
        curr_stages = train_df.filter(pl.col("target_stage_seq") == k).sort("shipment_id")
        
        paired = curr_stages.join(
            prev_stages.select(["shipment_id", "target_accumulated_delay"]),
            on="shipment_id",
            suffix="_prev"
        )
        
        if len(paired) > 10:
            corr_val = float(np.corrcoef(
                paired["target_accumulated_delay"].to_numpy(),
                paired["target_accumulated_delay_prev"].to_numpy()
            )[0, 1])
        else:
            corr_val = 0.0
            
        autocorr[f"stage_{k-1}_to_{k}"] = corr_val

    split_metadata = {
        "n_train_shipments": n_train,
        "n_test_shipments": n_total - n_train,
        "n_train_records": len(train_df),
        "n_test_records": len(test_df),
        "autocorrelations": autocorr
    }

    return train_df, test_df, split_metadata


if __name__ == "__main__":
    fe = FeatureExtractor()
    df = fe.build_dataset_matrix()
    train_df, test_df, meta = create_out_of_time_split(df)
    print("Train records:", meta["n_train_records"], "| Test records:", meta["n_test_records"])
    print("Stage Autocorrelations:", meta["autocorrelations"])