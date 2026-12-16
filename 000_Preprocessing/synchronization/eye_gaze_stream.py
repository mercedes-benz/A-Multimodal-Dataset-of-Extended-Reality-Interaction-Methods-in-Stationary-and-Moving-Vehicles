# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Read and resample the eye tracker stream."""

from .resampling import read_clipped, resample_stream

DTYPES = {
    "UnixEpoch_ms": "float64",
    "Frame": "int32",
    "GazeOutputFrequencyHz": "category",
    "HMDPosition_Local_x": "float32",
    "HMDPosition_Local_y": "float32",
    "HMDPosition_Local_z": "float32",
    "HMDRotation_Local_x": "float32",
    "HMDRotation_Local_y": "float32",
    "HMDRotation_Local_z": "float32",
    "HMDRotation_Local_w": "float32",
    "HMDPosition_World_x": "float32",
    "HMDPosition_World_y": "float32",
    "HMDPosition_World_z": "float32",
    "HMDRotation_World_x": "float32",
    "HMDRotation_World_y": "float32",
    "HMDRotation_World_z": "float32",
    "HMDRotation_World_w": "float32",
    "GazeStatus": "category",
    "LeftGazeCalibrationQuality": "category",
    "RightGazeCalibrationQuality": "category",
    "CombinedGazeForward_x": "float32",
    "CombinedGazeForward_y": "float32",
    "CombinedGazeForward_z": "float32",
    "CombinedGazePosition_x": "float32",
    "CombinedGazePosition_y": "float32",
    "CombinedGazePosition_z": "float32",
    "InterPupillaryDistanceInMM": "category",
    "LeftEyeStatus": "category",
    "LeftEyeForward_x": "float32",
    "LeftEyeForward_y": "float32",
    "LeftEyeForward_z": "float32",
    "LeftEyePosition_x": "float32",
    "LeftEyePosition_y": "float32",
    "LeftEyePosition_z": "float32",
    "LeftEyeOpenness": "float32",
    "LeftPupilIrisDiameterRatio": "float32",
    "LeftPupilDiameterInMM": "float32",
    "LeftIrisDiameterInMM": "float32",
    "RightEyeStatus": "category",
    "RightEyeForward_x": "float32",
    "RightEyeForward_y": "float32",
    "RightEyeForward_z": "float32",
    "RightEyePosition_x": "float32",
    "RightEyePosition_y": "float32",
    "RightEyePosition_z": "float32",
    "RightEyeOpenness": "float32",
    "RightPupilIrisDiameterRatio": "float32",
    "RightPupilDiameterInMM": "float32",
    "RightIrisDiameterInMM": "float32",
    "FocusDistance": "float32",
    "FocusStability": "float32",
}
ROTATIONS = tuple(tuple(f"HMDRotation_{space}_{axis}" for axis in "xyzw") for space in ("Local", "World"))
GAZE_STATUS = {"VALID": 1, "INVALID": 0}
CALIBRATION_QUALITY = {"Invalid": 0, "Low": 1, "Medium": 2, "High": 3}


def resample_data(path, sep, frequency, end_time):
    data = read_clipped(path, sep, DTYPES, end_time, "Eyes")
    resampled = resample_stream(data, frequency, DTYPES, rotations=ROTATIONS)
    resampled["GazeStatus"] = resampled["GazeStatus"].replace(GAZE_STATUS)
    for column in ("LeftGazeCalibrationQuality", "RightGazeCalibrationQuality"):
        resampled[column] = resampled[column].replace(CALIBRATION_QUALITY)
    return resampled
