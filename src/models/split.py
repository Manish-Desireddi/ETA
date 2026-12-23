"""
Strict Out-of-Time Chronological Data Splitting & Autocorrelation Validation.
Partitions shipments at one instant: arrived before it (train) or departed after it (test).
Authored and engineered by Manish Kumar Desireddi.
"""

from typing import Any, Dict, Optional, Tuple
import datetime
import numpy as np
import polars as pl

from src.data.features import FeatureExtractor


def create_out_of_time_split(
    df: pl.DataFrame,
    cutoff_ts: datetime.datetime,
    test_end_ts: Optional[datetime.datetime] = None
) -> Tuple[pl.DataFrame, pl.DataFrame, Dict[str, Any]]:
    """
    Train on trips that arrived by cutoff_ts, test on trips that departed after it. Trips on the
    road at the cutoff belong to neither: their outcome was unknown when training would have run.
    """
    train_df = df.filter(pl.col("actual_arrival_ts") <= cutoff_ts)
    test_df = df.filter(pl.col("scheduled_departure_ts") > cutoff_ts)
    if test_end_ts is not None:
        test_df = test_df.filter(pl.col("scheduled_departure_ts") <= test_end_ts)
    n_total = df["shipment_id"].n_unique()
    n_train = train_df["shipment_id"].n_unique()
    n_test = test_df["shipment_id"].n_unique()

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
        "n_test_shipments": n_test,
        "n_in_flight_dropped": n_total - n_train - n_test if test_end_ts is None else None,
        "train_cutoff_ts": cutoff_ts.isoformat(),
        "n_train_records": len(train_df),
        "n_test_records": len(test_df),
        "autocorrelations": autocorr
    }

    return train_df, test_df, split_metadata


if __name__ == "__main__":
    fe = FeatureExtractor()
    df = fe.build_dataset_matrix()
    train_df, test_df, meta = create_out_of_time_split(df, fe.train_cutoff_ts)
    print("Train records:", meta["n_train_records"], "| Test records:", meta["n_test_records"])
    print("Stage Autocorrelations:", meta["autocorrelations"])