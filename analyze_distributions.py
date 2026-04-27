"""
Thin entry point for parametric FPTD distribution analysis.

Imports computation/fitting/training functions from distribution_algorithms
and plotting functions from distribution_plotting, then runs the main analysis.
"""

import argparse
import os

from distribution_algorithms import (
    create_output_directories,
    analyze_mechanism,
    export_gengamma_with_log_params,
    validate_gengamma_transform,
    fit_sparse_affine_relations_lasso_1se,
    validate_sparse_affine_gengamma_w1,
    train_mlp_NLL,
)
from distribution_plotting import (
    plot_w1_distance_comparison,
    plot_parameter_support_vs_samples,
    plot_gengamma_logparams_histograms,
    plot_w1_from_val_predictions,
    plot_fpt_distribution_comparison_from_FPTs,
    plot_nn_fptd_contour_comparison_adder_vs_sizer,
)


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Analyze parametric distributions for FPTDs',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze sizer mechanism with 100 samples
  python analyze_distributions.py --mechanism sizer --n_samples 100

  # Analyze adder mechanism with 100 samples
  python analyze_distributions.py --mechanism adder --n_samples 100

  # Analyze both mechanisms with 500 samples each
  python analyze_distributions.py --mechanism both --n_samples 500

  # Quick test with 5 samples
  python analyze_distributions.py --mechanism sizer --n_samples 5
        """
    )

    parser.add_argument('--mechanism', type=str, default='both', required=False,
                       choices=['sizer', 'adder', 'both'],
                       help='Which mechanism to analyze')
    parser.add_argument('--n_samples', type=int, default=1000,
                       help='Number of samples to analyze (default: 100)')
    parser.add_argument('--max_plots', type=int, default=30,
                       help='Maximum number of individual plots to generate (default: 10)')
    parser.add_argument("--onlyGenGamma", action="store_true",
                    help="Enable fitting only generalized gamma distribution.")
    parser.add_argument("--forceRecomputeAll", action="store_true",
                    help="Enable fitting all distributions.")
    parser.add_argument("--forceMLPtrain", action="store_true",
                    help="Enable fitting only generalized gamma distribution.")
    parser.add_argument("--mlp_train_mode", type=str, default="nll",
                    choices=["nll", "w1"],
                    help="MLP training method: 'nll' (negative log-likelihood on FPT samples, default) or 'w1' (W1 distance on gengamma params).")
    parser.add_argument("--analysisFolderName", type=str, default="distribution_analysis_results")
    


    args = parser.parse_args()

    print("\n" + "="*70)
    print("FPTD PARAMETRIC DISTRIBUTION ANALYSIS")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  Mechanism(s): {args.mechanism}")
    print(f"  Samples to analyze: {args.n_samples}")
    print(f"  Max individual plots: {args.max_plots}")

    # Run analysis
    if args.mechanism == 'both':
        mechanisms = ['sizer', 'adder']
    else:
        mechanisms = [args.mechanism]

    results = {}
    for mechanism in mechanisms:
        dirs = create_output_directories(mechanism, args.analysisFolderName)
        all_csv_file = os.path.join(dirs['mechanism'], 'all_samples_all_distributions.csv')
        if not(args.forceRecomputeAll) and os.path.exists(all_csv_file):
            print(f'{all_csv_file} already exists')
            results[mechanism] = None
        else:
            result = analyze_mechanism(mechanism, args.n_samples, args.max_plots, args.onlyGenGamma, args.analysisFolderName)
            if result is not None:
                results[mechanism] = result

        # Generate W1 distance comparison plot (whether results were just generated or already exist)
        plot_w1_distance_comparison(mechanism, dirs)
        plot_parameter_support_vs_samples(mechanism, dirs)

        # 1) Build/export gengamma + (mu, sigma^2, p)
        export_csv = export_gengamma_with_log_params(mechanism, dirs)

        # 2) Validate the transformation empirically with Wasserstein-1
        if False and args.forceRecomputeAll or not(os.path.exists(os.path.join(dirs['mechanism'], 'gengamma_transform_validation.txt'))):
            validate_gengamma_transform(mechanism, dirs, in_name=os.path.basename(export_csv), n_samples=2000000, seed=0, w1_abs_tol=5e-4, w1_rel_tol=5e-4)

        # After export_gengamma_with_log_params(...)
        plot_gengamma_logparams_histograms(mechanism, dirs)

        if args.forceRecomputeAll or not(os.path.exists(os.path.join(dirs['mechanism'], 'sparse_affine_gengamma_w1_two_curves_report.txt'))):

            # After export_gengamma_with_log_params(...)
            fit_sparse_affine_relations_lasso_1se(mechanism, dirs)

            validate_sparse_affine_gengamma_w1(
                mechanism, dirs,
                in_name="gengamma_with_logparams.csv",
                equations_name="sparse_affine_lasso_exclusive_equations.txt",
                n_samples=2000000,   # start moderate; increase later
                seed=0,
                w1_abs_tol=5e-4,
                w1_rel_tol=5e-4,
                max_rows=None      # set e.g. 200 for quick test
            )

        if args.forceRecomputeAll or args.forceMLPtrain or not(os.path.exists(os.path.join(dirs['mechanism'], 'mlp_gengamma_predictor.pt'))):
            if args.mlp_train_mode == "nll":
                train_mlp_NLL(
                    mechanism, dirs,
                    val_frac=0.2,
                    hidden_sizes=(128, 128, 64),
                    lr=1e-3,
                    weight_decay=1e-5,
                    dropout=0.02,
                    batch_size=64,
                    max_epochs=50,
                    patience=20,
                    # Phase 2 NLL
                    phase2_epochs=1000,
                    phase2_lr=1e-3,
                    phase2_patience=200,
                    n_fpt_per_entry=1000,
                )

        val_pred_csv = os.path.join(dirs['mechanism'], 'mlp_gengamma_val_predictions.csv')
        if os.path.exists(val_pred_csv):
            plot_w1_from_val_predictions(mechanism, dirs)
            plot_w1_from_val_predictions(mechanism, dirs, use_true_vs_true=True,
                                         plot_name="mlp_gengamma_w1_val_noise_floor.png")


    # Generate FPT distribution comparison plot if both mechanisms are being analyzed
    if len(mechanisms) == 2:
        plot_fpt_distribution_comparison_from_FPTs()

        # Example usage (in main or interactive):
        plot_nn_fptd_contour_comparison_adder_vs_sizer(
            #metric="mean",
            tau_values=(0.5, 5.0),
            n_alpha=100,
            n_xb=100,
            auto_ranges_from_pkl=True,
            show=False,
        )


    # Final summary
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)

    for mechanism in mechanisms:
        if mechanism in results:
            if not(results[mechanism] is None):
                print(f"\n{mechanism.upper()} results: {results[mechanism]['dirs']['mechanism']}/")

    print("\n")


if __name__ == '__main__':
    main()
