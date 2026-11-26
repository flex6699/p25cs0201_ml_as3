#!/bin/bash
# Copies the result figures used in the report and compiles main.pdf.
set -e
cd "$(dirname "$0")"
R=../results
mkdir -p figs
cp $R/q1/a_capacity_curves.png      figs/q1_capacity_curves.png
cp $R/q1/a_permutation_curves.png   figs/q1_permutation_curves.png
cp $R/q1/b_memorisation.png         figs/q1_memorisation.png
cp $R/q2/c_occlusion_curves.png     figs/q2_occlusion_curves.png
cp $R/q2/c_confusion_1_centre.png   figs/q2_confusion_centre.png
cp $R/q3/a_reconstructions.png      figs/q3_reconstructions.png
cp $R/q3/b_denoising_examples.png   figs/q3_denoising_examples.png
cp $R/q3/c_recon_vs_probe.png       figs/q3_recon_vs_probe.png
cp $R/q4/a_svm_sweep.png            figs/q4_svm_sweep.png
cp $R/q4/b_pair_cat_dog_compact.png figs/q4_pair_cat_dog_compact.png
cp $R/q4/b_pair_automobile_truck_compact.png figs/q4_pair_automobile_truck_compact.png
cp $R/q4/b_pair_bird_cat_compact.png figs/q4_pair_bird_cat_compact.png
cp $R/q4/c_contingency.png          figs/q4_contingency.png
TECTONIC=${TECTONIC:-tectonic}
$TECTONIC -X compile main.tex
