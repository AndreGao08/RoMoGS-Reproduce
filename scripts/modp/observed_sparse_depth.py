"""Place MODP's native axis depths at measured ORB image positions."""

import numpy as np
import torch

from scripts.fit_modp_reprojection_gauge import hash_file, load, save


def modp_valid(screen, depth, width, height):
    return ((screen[:, 0] >= 0) & (screen[:, 0] <= width - 1)
            & (screen[:, 1] >= 0) & (screen[:, 1] <= height - 1) & (depth > 0))


def rasterize_sparse(screen, depth, valid, width, height):
    positions = screen[valid].astype(np.int32)
    flat = positions[:, 1] * width + positions[:, 0]
    result = np.zeros(width * height, np.float32)
    # Match native NumPy assignment exactly, including duplicate pixel order.
    result[flat] = depth[valid]
    return result.reshape(height, width)


def native_coordinates(points, camera):
    homogeneous = np.concatenate((points, np.ones((len(points), 1), np.float32)), axis=1)
    local = (homogeneous @ camera.get_raw_pose().numpy().T)[:, :3]
    screen = local @ camera.K.numpy().T
    with np.errstate(divide="ignore", invalid="ignore"):
        pixel = screen[:, :2] / screen[:, 2:3]
    return pixel, local[:, 2]


def measured_coordinates(uv, native_width, native_height, width, height):
    return (uv + .5) * (width / native_width, height / native_height)


class ObservedSparseDepth:
    def __init__(self, directory, manifest_path, records):
        self.metadata = load(directory / "sidecar.json")
        self.path = directory
        arrays = directory / "observations.npz"
        if (self.metadata["source"]["manifest_sha256"] != hash_file(manifest_path)
                or self.metadata["observations_sha256"] != hash_file(arrays)):
            raise ValueError("The measured-pixel sidecar does not match this manifest or observation archive")
        self.arrays = np.load(arrays, allow_pickle=False)
        self.root = manifest_path.parent
        self.records = records
        self.frames = []
        expected = {str(r["dataset_index"]) for r in records if r.get("split") != "test"}
        if set(self.metadata["frames"]) != expected:
            raise ValueError("Measured pixel frame membership differs from the training manifest")

    def place(self, index, camera, points):
        record = self.records[index]
        assert record.get("split") != "test"
        frame = record["dataset_index"]
        row = self.metadata["frames"][str(frame)]
        assert row["landmarks_sha256"] == hash_file(self.root / record["landmarks"])
        width, height = camera.width, camera.height
        uv, z = native_coordinates(points, camera)
        measured = self.arrays[f"xy_{frame}"]
        assert len(points) == len(measured) == row["rows"]
        np.testing.assert_allclose(z, self.arrays[f"z_{frame}"], rtol=1e-6, atol=2e-6)
        native = modp_valid(uv, z, width, height)
        reconstructed = rasterize_sparse(uv, z, native, width, height)
        np.testing.assert_array_equal(reconstructed, camera.get_sparse_depth().numpy())
        relocated = measured_coordinates(measured, self.metadata["native_width"], self.metadata["native_height"],
                                         width, height)
        valid = native & modp_valid(relocated, z, width, height)
        result = rasterize_sparse(relocated, z, valid, width, height)
        levels = [torch.from_numpy(result)]
        for _ in range(1, camera.MAX_LEVEL):
            levels.append(camera.downsample(levels[-1], mode="depth"))
        camera.sparse_depths = levels
        moved = (relocated[valid].astype(np.int32) != uv[valid].astype(np.int32)).any(axis=1)
        self.frames.append(dict(dataset_index=frame, input_rows=len(z), native_valid_rows=int(native.sum()),
                                relocated_valid_rows=int(valid.sum()), rows_moved_to_different_cell=int(moved.sum()),
                                native_valid_but_invalid_measured=int((native & ~valid).sum()),
                                native_nonzero_pixels=int(np.count_nonzero(reconstructed)),
                                measured_nonzero_pixels=int(np.count_nonzero(result))))

    def save_audit(self, path):
        save(path, dict(sidecar=str(self.path), sidecar_sha256=hash_file(self.path / "sidecar.json"),
                        only_depth_pyramid_replaced=True, original_depth_raster_verified=True,
                        foreground_rule="positive depth and native geometric and measured screen validity",
                        conflict_rule="native input order / final duplicate row wins", frames=self.frames))
