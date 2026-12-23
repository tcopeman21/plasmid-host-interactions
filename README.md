# TRACE

Code for *Massively parallel screens of random DNA enable plasmid redesign for
higher yield*, Copeman et al., Nature Communications.

TRACE is a 1D U-Net that predicts how well a plasmid propagates in
*Escherichia coli* from sequence alone.

## Setup

    pip install -r requirements.txt

Python 3.10 or later. The figures run on a CPU. Training and fine-tuning need
a GPU.

## Data

The tables and the trained weights are not here, about 270 MB. Download them
from the record cited in the paper and unpack them beside the scripts as
`data/` and `models/`.

Illumina reads for the randomised insert library are at the European
Nucleotide Archive under PRJEB111928. Only scripts 01 to 09 read them.

## Running

The numbered scripts run in that order. 01 to 20 take arguments, so pass
`--help`. From 21 on they take none.

    01-06   reads to count tables
    07-10   counts to per-plasmid measurements
    11-16   random forest on part identity, SHAP, ablation
    17-18   five-fold cross-validation of the U-Net
    19-22   fine-tuning, validation, held-out tests
    23-30   benchmarks and sequence-feature tables
    31-43   the published figures
    44-45   the sequence and source data deposits

The unnumbered files are not steps. `unet.py`, `dataset.py`, `dna.py`,
`sliding_window.py`, `aggregate.py` and `predict.py` are the model, imported
by scripts 17 to 20. `figure_panels.py` holds the drawing helpers the figure
scripts import.

## Which script draws which figure

| figure | script |
|---|---|
| S1 | `42_make_nanopore_validation.py` |
| S2 | `43_make_host_metric_correlations.py` |
| S5 | `44_make_transcription_profiles.py` |
| 2B, 2C, 2D | `10_mechanism_analysis.py` |
| 2E, S7 | `16_run_pairwise_ranking_ablation.py` |
| 3D, S9 | `11_train_random_forest.py`, then `12_evaluate_random_forest.py --held-out` |
| 3E, 3F, 3G | `13_shap_main_effects.py`, then `14` and `15` |
| 4B, 4C, 4E, 4F | `31_make_figure4_graphs.py` |
| 5B | `32_make_profile_pair_796.py` |
| 5C | `33_make_recoded_part_row.py` |
| 5E | `34_make_validation_rows.py` |
| S10 | `35_make_measurement_agreement.py` |
| S11 | `36_make_library_validation.py` |
| S12 | `37_make_at_tract_effects.py` |
| S13 | `38_make_degenerate_library_prediction.py` |
| S14 | `39_make_finetuning_data_requirement.py` |
| S15 | `40_make_plasmid_burden_profiles.py` |
| S16 | `27_make_part_parameters.py`, then `41_make_codon_adaptation_index.py` |
| S17 | `45_make_part_profiles.py` |
| S18 | `46_make_mammalian_expression.py` |

Figures 1, 2A, 3A, 3C, 4A, 4D and 5A are schematics. Figures 2F and 5D are
tables set in the figure. Figures S1 to S6 and S8 are measurements made before
these screens and are not drawn here.

## Needs more than the deposit

    07, 08    pysam
    13        shap
    23        a GPU, and a prepared insert pickle that is not deposited
    26, 28-30 the Promoter Calculator package, which is not on PyPI

Their outputs are all in the deposited tables, so the figures redraw without
them.

## Citation

Copeman et al. Massively parallel screens of random DNA enable plasmid
redesign for higher yield. *Nature Communications* (in press).
