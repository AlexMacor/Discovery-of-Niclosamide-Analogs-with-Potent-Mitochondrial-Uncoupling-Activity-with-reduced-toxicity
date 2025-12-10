#!/bin/bash
#SBATCH --job-name=qsar_loo_run
#SBATCH --time=20:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --account=PAA0203
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null


module load cuda/12.4.1 miniconda3/24.1.2-py310

conda activate uncoupler_qsar

which python 
Run all workflows in parallel

# Run the exhaustive combination workflow for alessio
(
  echo "Running exhaustive combination workflow... nic_alessio_features-updated.csv"
  python examples/exhausive_comb_workflow.py \
    --features data/updated_feature/nic_alessio_features-updated.csv \
    --targets data/updated_feature/nic_all_activity_updated.csv \
    --results results/comprehensive_qsar/exhausive_comb_alessio_loo \
    --n_jobs 8 \
    > logs/logs_exhausive_comb_alessio_loo.log 2>&1
) &

# Run the exhaustive combination workflow for NoPi
(
  echo "Running exhaustive combination workflow... nic_all_combined_features_NoPi.csv"
  python examples/exhausive_comb_workflow.py \
    --features data/updated_feature/nic_all_combined_features_NoPi.csv \
    --targets data/updated_feature/nic_all_activity_updated.csv \
    --results results/comprehensive_qsar/exhausive_comb_all_NoPi \
    --n_jobs 8 \
    > logs/logs_exhausive_comb_all_NoPi.log 2>&1
) &

# Run the exhaustive combination workflow for pi_sums
(
  echo "Running exhaustive combination workflow... nic_all_combined_features_with_pi_sums.csv"
  python examples/exhausive_comb_workflow.py \
    --features data/updated_feature/nic_all_combined_features_with_pi_sums.csv \
    --targets data/updated_feature/nic_all_activity_updated.csv \
    --results results/comprehensive_qsar/exhausive_comb_all_with_pi_sums \
    --n_jobs 8 \
    > logs/logs_exhausive_comb_all_with_pi_sums.log 2>&1
) &

# Run the feature selection workflow for alessio
(
  echo "Running test workflow... nic_alessio_features-updated.csv"
  python examples/feature_selection_workflow.py \
    --features data/updated_feature/nic_alessio_features-updated.csv \
    --targets data/updated_feature/nic_all_activity_updated.csv \
    --results results/comprehensive_qsar/feature_selection_alessio \
    --n_jobs 8 \
    > logs/logs_feature_selection_alessio.log 2>&1
) &

# Run the feature selection workflow for NoPi
(
  echo "Running test workflow... nic_all_combined_features_NoPi.csv"
  python examples/feature_selection_workflow.py \
    --features data/updated_feature/nic_all_combined_features_NoPi.csv \
    --targets data/updated_feature/nic_all_activity_updated.csv \
    --results results/comprehensive_qsar/feature_selection_all_NoPi \
    --n_jobs 8 \
    > logs/logs_feature_selection_all_NoPi.log 2>&1
) &

# Run the feature selection workflow for pi_sums
(
  echo "Running test workflow... nic_all_combined_features_with_pi_sums.csv"
  python examples/feature_selection_workflow.py \
    --features data/updated_feature/nic_all_combined_features_with_pi_sums.csv \
    --targets data/updated_feature/nic_all_activity_updated.csv \
    --results results/comprehensive_qsar/feature_selection_all_with_pi_sums \
    --n_jobs 8 \
    > logs/logs_feature_selection_all_with_pi_sums.log 2>&1
) &


echo "Running all workflows in parallel..."

# Run exhaustive combination workflow for pi_sums_reduced
(
  echo "Running exhaustive combination workflow... nic_all_combined_features_with_pi_sums_reduced.csv"
  python examples/exhausive_comb_workflow.py \
      --features data/updated_feature/nic_all_combined_features_with_pi_sums_reduced.csv \
      --targets data/updated_feature/nic_all_activity_updated.csv \
      --results results/comprehensive_qsar/exhausive_comb_all_with_pi_sums_reduced \
      --n_jobs 8 \
      > logs/logs_exhausive_comb_all_with_pi_sums_reduced.log 2>&1
) &

# Run feature selection workflow for pi_sums_reduced
(
  echo "Running test workflow... nic_all_combined_features_with_pi_sums_reduced.csv"
  python examples/feature_selection_workflow.py \
      --features data/updated_feature/nic_all_combined_features_with_pi_sums_reduced.csv \
      --targets data/updated_feature/nic_all_activity_updated.csv \
      --results results/comprehensive_qsar/feature_selection_all_with_pi_sums_reduced \
      --n_jobs 8 \
      > logs/logs_feature_selection_all_with_pi_sums_reduced.log 2>&1
) &

# Run exhaustive combination workflow for reduced
(
  echo "Running exhaustive combination workflow... nic_all_combined_features_reduced.csv"
  python examples/exhausive_comb_workflow.py \
      --features data/updated_feature/nic_all_combined_features_reduced.csv \
      --targets data/updated_feature/nic_all_activity_updated.csv \
      --results results/comprehensive_qsar/exhausive_comb_all_reduced \
      --n_jobs 8 \
      > logs/logs_exhausive_comb_all_reduced.log 2>&1
) &

# Run feature selection workflow for reduced
(
  echo "Running test workflow... nic_all_combined_features_reduced.csv"
  python examples/feature_selection_workflow.py \
      --features data/updated_feature/nic_all_combined_features_reduced.csv \
      --targets data/updated_feature/nic_all_activity_updated.csv \
      --results results/comprehensive_qsar/feature_selection_all_reduced \
      --n_jobs 8 \
      > logs/logs_feature_selection_all_reduced.log 2>&1
) &



# # Run exhaustive combination analysis with bootstrapping for reduced features
# (
#   echo "Running exhaustive combination analysis with bootstrapping... nic_all_combined_features_reduced.csv"
#   python examples/exhausive_comb_analysis.py \
#       --features data/updated_feature/nic_all_combined_features_reduced.csv \
#       --targets data/updated_feature/nic_all_activity_updated.csv \
#       --results results/analysis/feature_bootstrapping_all_reduced \
#       --n_jobs 24 \
#       --n_features 6 \
#       --max_features 100 \
#       --significance 0.05 \
#       --min_q2_threshold 0.5 \
#       > logs/logs_exhaustive_comb_analysis_bootstrapping_reduced.log 2>&1
# ) &

# # Run exhaustive combination analysis with bootstrapping for pi_sums_reduced features
# (
#   echo "Running exhaustive combination analysis with bootstrapping... nic_all_combined_features_with_pi_sums.csv"
#   python examples/exhausive_comb_analysis.py \
#       --features data/updated_feature/nic_all_combined_features_with_pi_sums.csv \
#       --targets data/updated_feature/nic_all_activity_updated.csv \
#       --results results/analysis/feature_bootstrapping_all_with_pi_sums \
#       --n_jobs 24 \
#       --n_features 6 \
#       --max_features 100 \
#       --significance 0.05 \
#       --min_q2_threshold 0.5 \
#       > logs/logs_exhaustive_comb_analysis_bootstrapping_pi_sums.log 2>&1
# ) &





wait
echo "All parallel workflows completed."

echo "All workflows completed."
