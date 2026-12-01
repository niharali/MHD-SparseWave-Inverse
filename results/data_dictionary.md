# Source data for the MHD sparse-wave inverse study

## Units and conventions

The channel half-width, shear velocity scale, reference density and magnetic permeability are unity in the dimensionless equations. The squared-field parameter is m. The dimensionless magnetic magnitude is sqrt(m), and d is shear thickness in channel half-widths. A complex frequency has real part equal to its oscillation frequency and imaginary part equal to its exponential growth rate for a disturbance proportional to exp[i(kx−ωt)]. The complex phase speed is c=ω/k. A row marked unresolved or an array value NaN indicates that the selected root failed the numerical acceptance rule. Repeated noise draws at one state share its physical parameters.

## Forward spectrum

| File | Unit of observation and fields |
|---|---|
| solver_formulation_comparison.csv | Candidate roots from alternative operator discretizations. Rows identify formulation and resolution. Real and imaginary components describe phase speed or frequency as labelled in the column. |
| solver_flux_offgrid.csv | Candidate eigenfunctions by formulation and resolution, with residuals independently evaluated on a quadrature mesh. |
| solver_exact_checks.csv | Individual analytic, symmetry or identifiability checks and numerical errors. |
| solver_energy_adjoint.csv | Energy, residual and eigenvalue sensitivity checks. Error and derivative columns retain the scale and statistic in their header. |
| solver_refinement_profiles.csv | Parameter, wavenumber and profile comparisons among solver meshes. Acceptance flags record which cases passed the full resolution and cross-method checks. |
| solver_validation.json | Aggregates for the solver checks. |
| solver_diagnostic.* | Figure plotted from the formulation, off-grid and refinement CSVs. |

## Frequency tables and inverse estimates

| File | Unit of observation and fields |
|---|---|
| lookup_modes.csv | 441 tanh grid points × six wavenumbers. case_id is a lookup-row index. cheb_re, cheb_im, fv_re and fv_im are computed frequency components. solver_mismatch is the complex difference divided by the finite-volume amplitude. true_re and true_im give the accepted lookup frequency, with NaN for unresolved entries. |
| model_grid.npz | Arrays mg (21 magnetic coordinates), dg (21 thicknesses), ks (six wavenumbers) and complex omega[magnetic index, thickness index, wavenumber index]. |
| inverse_cases.csv | 128 tanh states plus 32 erf and 32 algebraic states. For alternate profiles, case_id identifies the same m and d as the tanh state with that ID. Accepted test frequencies come from the finer finite-volume solver. Column conventions parallel lookup_modes.csv. |
| design_scores.csv | Candidate subsets. indices are zero-based wavenumber indices. median_logdet is the prior-grid median log determinant for standardized parameters, up to a constant common to equal-budget designs. grid_nodes is the common number of finite derivative sites. |
| inverse_estimates.csv.gz | One row per profile, state, noise_fraction (column noise), replicate, budget and design. grid_ denotes coarse-grid likelihood estimates, fine_ the interpolated likelihood estimates, and post_ the posterior means. post_B is the posterior mean of sqrt(m). q05_ and q95_ are marginal posterior quantiles. index_set lists selected zero-based indices in order, for example 0145. |
| inverse_summary.csv | Errors, bias, root mean square errors, marginal coverage and widths by profile, noise, budget, design and estimator. Fitting counts distinguish physical cases from repeat realizations. Empty interval metrics apply to methods without intervals or to the zero-noise exercise. |
| inverse_summary.json | Dimensions, eligibility counts, selected wavenumbers and channel noise scales before multiplication by the requested noise fraction. |
| inverse_comparison.* | Figure of fixed-cohort median absolute errors, drawn from inverse_summary.csv. |

## Local geometry, ambiguity and sensitivity analyses

| File | Contents |
|---|---|
| identifiability_local.csv and identifiability.json | Conditioning of the local noise-weighted Jacobian at interior lookup nodes and the summary of the separate identifiability diagnostic. |
| identifiability_pair_search.csv, identifiability_selected_pair.csv, separated_pair_modes.csv | Distinct-state library search using a minimum Euclidean distance in standardized parameter space. The chosen example minimizes the one-channel frequency distance. The per-mode table gives differences in component-noise units. identifiability.* figure files use these sources. |
| local_geometry.csv and .json | Finite differences at independent test points. sigma_min/max refer to the noise-weighted Jacobian for unit-range parameters. cosine is the dot product of normalized columns. weak_slope gives Δd/Δm along its weakest right singular vector. |
| separated_pairs.csv and ambiguity_summary.json | A second search requires separations of at least one quarter of the range in **each** coordinate. Each row gives a state's nearest eligible partner in noise-weighted frequency space. The summary also reports whole-state paired bootstrap contrasts and their percentile endpoints. |
| ambiguous_spectra.csv and spectral_ambiguity.* | Per-wavenumber components and standard deviations for the nearest six-mode pair under the two-coordinate rule. The figure also uses counts from ambiguity_summary.json. |
| two_point_limit.json | High-resolution checks for that pair, equal-prior optimum classification error and lower bounds on worst-case absolute risk for its two coordinates. |
| model_grid_refined.npz, forward_interpolation_errors.csv, refined_four_mode_estimates.csv, inverse_refinement.json | A 41×41 parameter table, errors of the 21×21 and 41×41 interpolants against independent frequencies, and the four-mode estimates for identical noise draws using the refined table. |
| profile_mismatch_common_cohort.csv and profile_mismatch.* | Four-channel fixed-tanh model fits on common physical states across three truth families. Noise draws are independent across families. The figure uses the aggregated table. |
| model_grid_erf.npz, model_grid_algebraic.npz, profile_uncertainty_estimates.csv and profile_uncertainty_summary.csv | Separate test of a known family, fixed tanh family and a three-family posterior. All families and estimators use the same noise draw at each state and repeat. Widths, coverage and errors are marginal; true_profile_mass_if_mixture is the posterior mass assigned to the generating family by the mixture. |

## Trace and neural experiments

| File | Contents |
|---|---|
| trace_example.csv and trace_extraction.* | Example two-station signals and corresponding trace-extraction figure. |
| trace_frequency_fits.csv | Fitted complex component means and covariances by state, repeat, contamination and temporal window. |
| trace_parameter_fits.csv and trace_summary.json | Six-frequency inverse estimates and summary errors across the eight physical states in the trace experiment. |
| neural_pilot.csv and neural_summary.json | Direct and neural trial-space fits by state and feature seed. m_hat and d_hat are estimates. validation_residual is the independent-site neural residual where applicable, nfev is the objective evaluation count, success records optimizer termination and cost is its final objective. |

## Reproduction record

run_manifest.json records the measured runtime environment, stages, outputs and source SHA-256 hashes of the clean master run. stage_logs contains its individual stage output. Additional archived .log files contain console output from development runs. Figure files with the same basename and different extensions contain the same data.

## Extended Data figures

1. extended_data_fig_1 uses forward_interpolation_errors.csv. Both distributions use the intersection of finite (case_id, k) pairs for the two lookup grids.
2. extended_data_fig_2 uses design_scores.csv. Each dot is a wavenumber subset. The objective uses unit common noise multiplier.
3. extended_data_fig_3 rescales the 128-interval Chebyshev distance in two_point_limit.json using the exact equal-prior Gaussian formula. Its curve is an analytical prediction for a fixed pair.
4. extended_data_fig_4 uses inverse_summary.csv. Coverage is the fraction of fixed-design realizations in the nominal 90% marginal intervals, with 124 complete cases and 12 noise draws per case at each nonzero noise fraction.
5. extended_data_fig_5 uses profile_uncertainty_summary.csv. Thickness coverage and interval width use a common set of 31 states, 12 draws per state, four measured frequencies, and 2% noise.
