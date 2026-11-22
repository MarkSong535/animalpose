"""The experiment layer ("behavior layer v3"): turns tracked keypoints into the labelled states of an
experiment setup, with rules a person can check. A port of the Rust engine's ``rust/src/assay``,
module for module, so a Python-only install scores experiments end to end and writes the same files.

Learned models stop at keypoints. Everything after that is geometry, written in body lengths (BL),
box units or arena fractions, so no rule depends on the resolution or camera distance:

==========================================================================  =====================================
Stage                                                                       Module
==========================================================================  =====================================
Inputs: the test animal's 2D track, its 3D keypoints, side-view tracks      :mod:`~animalpose.assay.input`
Arena geometry: floor, zones, cups (arena network, calibration, vision)     :mod:`~animalpose.assay.arena_model`,
                                                                            :mod:`~animalpose.assay.arena`,
                                                                            :mod:`~animalpose.assay.maze`
Which cups hold an animal, from the side view                               :mod:`~animalpose.assay.cage`
Per-frame features (BL, head direction, speed, compactness, motion)        :mod:`~animalpose.assay.features`,
                                                                            :mod:`~animalpose.assay.motion`
Rules, one module per behavior or location                                  :mod:`~animalpose.assay.modules`
The learned classifier of the three-chamber box                             :mod:`~animalpose.assay.learned`
States over time: hysteresis, dwell, gap merging, minimum bouts, priority   :mod:`~animalpose.assay.temporal`
Per-frame CSV, per-video summary, run manifest; atomic, staged, resumable   :mod:`~animalpose.assay.output`
==========================================================================  =====================================

An experiment setup is a list of modules plus their parameters, all under ``assay:`` in the pipeline
config (:mod:`~animalpose.assay.config`; every key at its default in ``configs/assay_example.yaml``).
"""

from animalpose.assay.config import AssayConfig, defaults
from animalpose.assay.output import Options, Report, recording_safe, run_config, run_dir

__all__ = ["AssayConfig", "Options", "Report", "defaults", "recording_safe", "run_config", "run_dir"]
