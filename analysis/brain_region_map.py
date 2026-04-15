# coding=utf-8
"""
Brain region definitions for gradient attribution analysis.

SYNTHSEG_LABELS: Maps region names to FreeSurfer aparc+aseg integer label IDs
    as output by mri_synthseg --parc. Used in Steps 3-5 to generate binary masks
    and map them to video patch tokens.

DISEASE_REGION_MAP: Maps each radiology task/disease to the clinically expected
    primary brain regions. Used in Step 8 to interpret layer attribution scores.
"""

# ---------------------------------------------------------------------------
# SynthSeg aparc+aseg label → region name mapping
# Subcortical labels (< 100): FreeSurfer standard
# Cortical labels (1000-2035): Desikan-Killiany atlas (lh=1xxx, rh=2xxx)
# ---------------------------------------------------------------------------
SYNTHSEG_LABELS: dict[str, list[int]] = {
    # --- Hippocampal complex ---
    "hippocampus_L":           [17],
    "hippocampus_R":           [53],
    "entorhinal_L":            [1006],
    "entorhinal_R":            [2006],
    "parahippocampal_L":       [1016],
    "parahippocampal_R":       [2016],

    # --- Temporal lobe ---
    "temporal_lobe_L":         [1030, 1015, 1009, 1016, 1033, 1034],
    "temporal_lobe_R":         [2030, 2015, 2009, 2016, 2033, 2034],
    # superior/middle/inferior temporal gyrus + transverse temporal + banks STS
    "temporal_gyri_L":         [1030, 1015, 1001],
    "temporal_gyri_R":         [2030, 2015, 2001],

    # --- Frontal lobe ---
    "frontal_lobe_L":          [1027, 1003, 1028, 1012, 1014, 1019, 1020, 1024, 1032],
    "frontal_lobe_R":          [2027, 2003, 2028, 2012, 2014, 2019, 2020, 2024, 2032],
    # superior/middle/inferior frontal + precentral + SFG + MFG + IFG
    "prefrontal_L":            [1027, 1003, 1028],
    "prefrontal_R":            [2027, 2003, 2028],

    # --- Parietal lobe ---
    "parietal_lobe_L":         [1008, 1025, 1029, 1031],
    "parietal_lobe_R":         [2008, 2025, 2029, 2031],

    # --- Occipital lobe ---
    "occipital_lobe_L":        [1011, 1013, 1021],
    "occipital_lobe_R":        [2011, 2013, 2021],

    # --- Cingulate cortex ---
    "cingulate_L":             [1002, 1010, 1023, 1026],
    "cingulate_R":             [2002, 2010, 2023, 2026],

    # --- Insula ---
    "insula_L":                [1035],
    "insula_R":                [2035],

    # --- Deep grey structures ---
    "thalamus_L":              [10],
    "thalamus_R":              [49],
    "caudate_L":               [11],
    "caudate_R":               [50],
    "putamen_L":               [12],
    "putamen_R":               [51],
    "pallidum_L":              [13],
    "pallidum_R":              [52],
    "basal_ganglia_L":         [11, 12, 13],
    "basal_ganglia_R":         [50, 51, 52],
    "amygdala_L":              [18],
    "amygdala_R":              [54],

    # --- White matter ---
    "white_matter_L":          [2],
    "white_matter_R":          [41],
    "periventricular_WM":      [77],   # WM-hypointensities label
    "cerebellum_WM_L":         [7],
    "cerebellum_WM_R":         [46],

    # --- Ventricles ---
    "lateral_ventricle_L":     [4],
    "lateral_ventricle_R":     [43],
    "third_ventricle":         [14],
    "fourth_ventricle":        [15],

    # --- Posterior fossa ---
    "brainstem":               [16],
    "cerebellum_L":            [8],
    "cerebellum_R":            [47],

    # --- Compound ROIs ---
    "whole_cortex_L":          list(range(1000, 1036)),
    "whole_cortex_R":          list(range(2000, 2036)),
    "whole_brain":             list(range(1, 256)),
}


# ---------------------------------------------------------------------------
# Disease → clinically expected primary brain regions
# Used in Step 8 to focus layer attribution scoring on task-relevant ROIs
# ---------------------------------------------------------------------------
DISEASE_REGION_MAP: dict[str, dict] = {
    "Hemorrhage": {
        "primary_regions": [
            "whole_cortex_L",
            "whole_cortex_R",
            "basal_ganglia_L",
            "basal_ganglia_R",
            "thalamus_L",
            "thalamus_R",
            "brainstem",
        ],
        "modality_priority": ["SWI", "T2_STAR", "T1", "FLAIR"],
        "rationale": (
            "Hemorrhage detected on SWI/GRE as blooming artifacts. "
            "Hypertensive hemorrhage preferentially affects deep nuclei "
            "(basal ganglia, thalamus, brainstem); lobar hemorrhage is cortical."
        ),
    },
    "TemporalAtrophy": {
        "primary_regions": [
            "hippocampus_L",
            "hippocampus_R",
            "entorhinal_L",
            "entorhinal_R",
            "parahippocampal_L",
            "parahippocampal_R",
            "temporal_lobe_L",
            "temporal_lobe_R",
        ],
        "modality_priority": ["T1", "FLAIR"],
        "rationale": (
            "Hippocampal and medial temporal lobe atrophy is the hallmark of "
            "Alzheimer's disease and related dementias. Coronal T1 is optimal "
            "for volumetric assessment."
        ),
    },
    "FrontalAtrophy": {
        "primary_regions": [
            "frontal_lobe_L",
            "frontal_lobe_R",
            "cingulate_L",
            "cingulate_R",
            "temporal_lobe_L",
            "temporal_lobe_R",
        ],
        "modality_priority": ["T1"],
        "rationale": (
            "Frontal-predominant cortical atrophy with perisylvian or "
            "anterior temporal involvement. Pattern of frontotemporal dementia "
            "(bvFTD/PNFA/SD). Anterior cingulate also commonly affected."
        ),
    },
    "Infarcts": {
        "primary_regions": [
            "basal_ganglia_L",
            "basal_ganglia_R",
            "thalamus_L",
            "thalamus_R",
            "white_matter_L",
            "white_matter_R",
            "periventricular_WM",
            "whole_cortex_L",
            "whole_cortex_R",
        ],
        "modality_priority": ["FLAIR", "DWI", "T1"],
        "rationale": (
            "Lacunar infarcts commonly in deep perforator territory (basal ganglia, "
            "thalamus, internal capsule). Deep WM and periventricular WM infarcts "
            "visible as FLAIR hyperintensities. Cortical infarcts in arterial territory."
        ),
    },
    "Stroke": {
        "primary_regions": [
            "whole_cortex_L",
            "whole_cortex_R",
            "basal_ganglia_L",
            "basal_ganglia_R",
            "brainstem",
            "cerebellum_L",
            "cerebellum_R",
        ],
        "modality_priority": ["DWI", "FLAIR", "T1", "SWI"],
        "rationale": (
            "Acute territorial infarct in MCA/ACA/PCA/posterior circulation territory. "
            "DWI restriction is the primary finding; cortex and deep grey most affected. "
            "Posterior circulation strokes involve brainstem and cerebellum."
        ),
    },
    "WhiteMatterHyperintensity": {
        "primary_regions": [
            "periventricular_WM",
            "white_matter_L",
            "white_matter_R",
        ],
        "modality_priority": ["FLAIR", "T2"],
        "rationale": (
            "WMH appear as periventricular and deep white matter FLAIR/T2 "
            "hyperintensities due to small vessel disease, demyelination, or "
            "gliosis. Periventricular region most reliably affected."
        ),
    },
}


def get_primary_labels(disease: str) -> list[int]:
    """Return the flat list of SynthSeg label IDs for a disease's primary regions."""
    labels: list[int] = []
    for region in DISEASE_REGION_MAP[disease]["primary_regions"]:
        labels.extend(SYNTHSEG_LABELS.get(region, []))
    return sorted(set(labels))


def get_all_region_names() -> list[str]:
    return sorted(SYNTHSEG_LABELS.keys())
