import spotiflow
import numpy as np
from os import path
from pathlib import Path
import pandas as pd
from IPython.display import display
from matplotlib import pyplot as plt
from laptrack import LapTrack
from laptrack import datasets
import shapely

# -----------------------------------------------------------------------------------------------------------------------------------------------------------------

def filter_and_map_spots_single_frame(cells: list, spots_df: pd.DataFrame) -> pd.DataFrame:
    """
    Maps a single-frame DataFrame of loci to a list of cells.
    Spots not contained within any cell are automatically dropped.
    
    Expected spots_df columns: ['position_x', 'position_y']
    """
    # 1. Work on a copy to prevent SettingWithCopyWarnings
    df = spots_df.copy()
    df['cell_id'] = -1 
    
    # 2. Extract valid cells
    valid_cells = [c for c in cells if c.is_valid and c.global_polygon is not None]
    
    # If no cells exist or the dataframe is empty, return an empty dataframe immediately
    if not valid_cells or df.empty:
        return df[df['cell_id'] != -1].copy()
        
    polygons = [c.global_polygon for c in valid_cells]
    cell_ids = np.array([c.cell_id for c in valid_cells])
    
    # 3. Build the spatial index
    tree = shapely.STRtree(polygons)
    
    # 4. Extract coordinates and query the tree
    loci_xy_array = df[['position_x', 'position_y']].to_numpy()
    loci_points = shapely.points(loci_xy_array)
    
    locus_indices, poly_indices = tree.query(loci_points, predicate="within")
    
    # 5. Map the results back to the original DataFrame
    # locus_indices correspond to the row order, but we must use the true Pandas index
    original_indices = df.index[locus_indices]
    matched_cell_ids = cell_ids[poly_indices]
    
    # Drop the matched IDs into the exact correct rows
    df.loc[original_indices, 'cell_id'] = matched_cell_ids
        
    # 6. Filter out all background spots at once (where cell_id is still -1)
    filtered_df = df[df['cell_id'] != -1].copy()
    filtered_df['cell_id'] = filtered_df['cell_id'].astype(int)
    
    return filtered_df

# -----------------------------------------------------------------------------------------------------------------------------------------------------------------

def run_spotiflow(tracking_array, model, local_cell_registry, prob_thresh):
    spots_df = pd.DataFrame()
    cells = local_cell_registry.values()

    for idx, frame in enumerate(tracking_array, start=1):
        points, details = model.predict(frame, subpix=True, prob_thresh=prob_thresh, verbose=False)

        if len(points) == 0:
            continue
            
        frame_df = pd.DataFrame({
            "frame": idx,
            "position_x": tuple(points[:,1]),
            "position_y": tuple(points[:,0]),
            "intensity": tuple(map(float, details.intens))
        })
        
        cleaned_frame_df = filter_and_map_spots_single_frame(cells, frame_df)

        if not cleaned_frame_df.empty:
            spots_df = pd.concat([spots_df, cleaned_frame_df], ignore_index=True)
            
    return spots_df

# -----------------------------------------------------------------------------------------------------------------------------------------------------------------

def initialize_laptrack_object(max_distance):
    lt = LapTrack(
        metric="sqeuclidean",  # The similarity metric for particles. See `scipy.spatial.distance.cdist` for allowed values.
        splitting_metric="sqeuclidean",
        merging_metric="sqeuclidean",
        # the square of the cutoff distance for the "sqeuclidean" metric
        cutoff=max_distance**2,
        splitting_cutoff=False,  # or max_distance**2 for non-splitting case
        merging_cutoff=False,  # or max_distance**2 for merging case
        gap_closing_max_frame_count=0,
    )
    return lt

# -----------------------------------------------------------------------------------------------------------------------------------------------------------------
    
def run_laptrack(lt, spots_df):
    track_df, split_df, merge_df = lt.predict_dataframe(
        spots_df.assign(weighted_cell_id=spots_df["cell_id"] * 100),
        coordinate_cols=[
            "position_x",
            "position_y",
            "weighted_cell_id",
        ],  # the column names for the coordinates
        frame_col="frame",  # the column name for the frame (default "frame")
    )

    return track_df

# -----------------------------------------------------------------------------------------------------------------------------------------------------------------

def map_locus_to_cell(track_df, local_cell_registry):
    """Maps (X, Y) image coordinates to continuous normalized cellular coordinates

    using sub-segment vector projection onto the cell mesh.

    Parameters
    ----------
    track_df : pd.DataFrame
        DataFrame containing spot entries with columns 'cell_id', 'position_x', 'position_y'.
    local_cell_registry : dict
        Registry mapping cell_id to cell objects containing 'mesh_grid', 'x_offset', and 'y_offset'.

    Returns
    -------
    updated_df : pd.DataFrame
        Copy of track_df with continuous 'cellular_position_x' (short-axis [-0.5, 0.5])
        and 'cellular_position_y' (long-axis [0.0, 1.0]).
    """
    normalized_coords = []

    for idx, spot in track_df.iterrows():
        # Safety check: If it's a background spot (-1) or missing cell, return NaNs
        if (
            pd.isna(spot.cell_id)
            or spot.cell_id not in local_cell_registry
            or spot.cell_id == -1
        ):
            normalized_coords.append((np.nan, np.nan))
            continue

        # Extract the specific cell object
        cell = local_cell_registry[spot.cell_id]
        mesh_grid = getattr(cell, "mesh_grid", None)

        if (
            mesh_grid is None
            or not isinstance(mesh_grid, np.ndarray)
            or mesh_grid.ndim < 3
            or mesh_grid.shape[0] < 2
        ):
            normalized_coords.append((np.nan, np.nan))
            continue

        # Translate global locus to local mesh coordinates
        x_offset = getattr(cell, "x_offset", 0.0)
        y_offset = getattr(cell, "y_offset", 0.0)
        local_x = spot.position_x - x_offset
        local_y = spot.position_y - y_offset
        locus_xy = np.array([local_x, local_y], dtype=float)

        # 1. Derive centerline nodes and local cell widths from mesh_grid (N, M, 2)
        left_contour = mesh_grid[:, 0, :]  # (N, 2)
        right_contour = mesh_grid[:, -1, :]  # (N, 2)

        centerline = (left_contour + right_contour) / 2.0  # (N, 2)
        widths = np.linalg.norm(
            left_contour - right_contour, axis=1
        )  # (N,)

        # 2. Compute centerline segment vectors
        seg_start = centerline[:-1]  # (N-1, 2)
        seg_end = centerline[1:]  # (N-1, 2)
        seg_vecs = seg_end - seg_start  # (N-1, 2)
        seg_lens_sq = np.sum(seg_vecs**2, axis=1)  # (N-1,)
        seg_lens = np.sqrt(seg_lens_sq)

        cum_lens = np.insert(np.cumsum(seg_lens), 0, 0.0)
        total_len = cum_lens[-1]

        if total_len == 0:
            normalized_coords.append((np.nan, np.nan))
            continue

        # 3. Continuous vector projection of locus_xy onto all segments
        pt_vecs = locus_xy - seg_start  # (N-1, 2)
        t = np.sum(pt_vecs * seg_vecs, axis=1) / np.maximum(seg_lens_sq, 1e-12)
        t_clamped = np.clip(t, 0.0, 1.0)

        proj_pts = seg_start + t_clamped[:, np.newaxis] * seg_vecs
        dists_sq = np.sum((locus_xy - proj_pts) ** 2, axis=1)

        # 4. Identify nearest segment
        best_seg = np.argmin(dists_sq)
        best_t = t_clamped[best_seg]
        best_proj = proj_pts[best_seg]

        # 5. Continuous long-axis (y) fraction [0.0 to 1.0]
        arc_length = cum_lens[best_seg] + best_t * seg_lens[best_seg]
        longitudinal_fraction = arc_length / total_len

        # 6. Continuous short-axis (x) fraction [-0.5 to 0.5]
        disp_vec = locus_xy - best_proj
        best_seg_vec = seg_vecs[best_seg]
        cross_z = best_seg_vec[0] * disp_vec[1] - best_seg_vec[1] * disp_vec[0]
        signed_dist = np.sign(cross_z) * np.sqrt(dists_sq[best_seg])

        # Interpolate local width at projection point
        w1, w2 = widths[best_seg], widths[best_seg + 1]
        local_width = w1 + best_t * (w2 - w1)

        lateral_fraction = signed_dist / np.maximum(local_width, 1e-6)

        normalized_coords.append((lateral_fraction, longitudinal_fraction))

    coords_arr = np.array(normalized_coords)
    updated_df = track_df.copy()
    updated_df["cellular_position_x"] = coords_arr[:, 0]
    updated_df["cellular_position_y"] = coords_arr[:, 1]
    return updated_df

# -----------------------------------------------------------------------------------------------------------------------------------------------------------------

def enforce_track_length_minimum(tracks_dataframe, minimum_track_length):
    
    track_lengths = tracks_dataframe.groupby('track_id')['track_id'].transform('size')
    filtered_tracks_df = tracks_dataframe[track_lengths >= minimum_track_length].copy()
    
    return filtered_tracks_df

# -----------------------------------------------------------------------------------------------------------------------------------------------------------------