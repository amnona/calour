# calour changelog
## Version 2026.12.20
New Features:
* Add dbname parameter to plot_diff_abundance_enrichment() to select the database used for the enrichment analysis (default 'dbbact', same as before)
* All the keys in a database section of the calour config file (i.e. dburl), and the section name (as dbname), are passed as keyword arguments to the database class constructor. Database classes should accept **kwargs (for older classes without **kwargs, only keys matching constructor parameters are passed)

Bug Fixes:
* Fix add_sample_metadata_as_features() leaving NaN in the _feature_id field of the newly added features (now set to the feature name, like other features)
* Fix doctests failing with numpy 2 scalar representation
* Fix "DataFrame is highly fragmented" PerformanceWarnings when reading a sample/feature metadata file with many (>100) numeric columns

## Version 2026.12.08
Bug Fixes:
* Update training.py to use iloc for indexing pandas Series in cross-validation loops (for compatibility with pandas 3)

## Version 2026.11.11
New Features:
* Add correlation_paired() - correlation with a numeric field where permutations are done only within each group (i.e. subject) defined by pair_field. Supports transform='pair_rank' (rank samples within each group), similar to diff_abundance_paired()

## Version 2026.11.10
Performance:
* Speed up join_experiments() on experiments with many features (feature position lookup is now a hash lookup instead of O(n^2) list search)

Bug Fixes:
* Fix UniRefExperiment.aggregate_uniref() counting each feature twice (uniref_ids listed each id twice and aggregated counts were doubled)

## Version 2026.09.25
New Features:
* Add UniRefExperiment.fetch_uniref_info() to prefetch uniref annotations for all features into the local database cache
* Add UniRefExperiment.aggregate_uniref() to create a new experiment with features aggregated by uniref annotation (common name / go term / organism)

Bug Fixes:
* Update to work with newer statsmodels package

## Version 2026.04.19
New Features:
* Add UniRefExperiment class for working with uniref data (sample * uniref_ids). interactive heatmap gene information is via the uniref_calour

## Version 2026.03.20
New Features:
* Add new gui type for plot: 'webagg', which generates an interactive html page for the heatmap and runs a server for it. Should work with remote server notebook.

## Version 2026.03.18
Bug Fixes:
* Support pandas 3
* Fix unit tests

## Version 2026.01.27
Bug Fixes:
* Update diff_abundance/diff_abundance_paired when using nan-mean-rank method, to remove features with nan effect_size (happens when groups contain all nan values)

## Version 2026.01.24
Bug Fixes:
* Update diff_abundance_paired() to work with nan-mean-rank method (change also affects diff_abundance() nan-mean-rank method, so expect different results compared to old version when using a given random_seed)

## Version 2026.01.15
Bug Fixes:
* fix downsample() to not ignore the keep_low parameter

## Version 2026.01.14
New feature:
* add support for "feature_group" in read_ms mzmine4-untargeted

## Version 2025.12.23
New features:
* add 'mzmine4-untargeted' to support untargeted read_ms file types

## Version 2025.11.25
Bugfix:
* update mzmine4 reading to support metadata

## Version 2025.11.23
New features:
* add 'mzmine4' to supported read_ms file types

## Version 2025.11.20
New features:
* add keep_low parameter to filtering.downsample(), so now has option to keep sample groups with total below the threshold instead of dropping them.
* add index_col parameter to calour.read() to define which sample_metadata file column has the unique sample index
* add add_noise parameter (with non-zero default) to CorrelationExperiment.from_dataframes() and CorrelationExperiment.from_data(), to fix approximation error when data contains many identical values.

## Version 2025.09.25
New features:
* Add data_index_col parameter to read() to enable using not the first column in the data file as the sampleID

Bug Fixes:
* Fix md5 error when creating new experiment with sample/feature metadata columns containing lists
* Fix normalize_compositional to normalize the data prior to selecting the features to remove

Incompatible changes:
* Change the defaults for read_ms() with the 'mzmine2' type to use tab as the data separator and use the 3rd column as the sample id in the data file

## Version 2025.09.14
New fetures:
* Add support for single string in filter_by_metadata (no need to supply list)

## Version 2025.09.11
New features:
* Modify _to_list so now filtering (such as filter_samples) works with np.array in the values
* Add add_agg_fields parameter to aggregate_by_metadata (default=True). When False, the function works faster (but does not create the aggregated fields in the metadata)

## Version 2025.08.25
New features:
* add FDR correction to CorrelationExperiment.from_feature_metadata_correlation() and set it to 'bh' by default

## Version 2025.2.5
New features:
* add filter_qvals() method to correlation experiment

## Version 2024.12.23
Bug Fixes:
* fix problem arising from inexact numpy matrix multiplication that resulted in more stringent dsFDR than requested when using the default 'meandiff' method


## Version 2024.8.31
New features:
* add shuffler optional parameter and improved data validation for analysis.correlation()

Bug Fixes:
* Update code and unit tests to work with new version of numpy/pandas/scipy/matplotlib (some of the functions are deprecated in newer versions)
* Bump requirements for numpy/pandas/scipy/matplotlib/python


## Version 2024.8.29
New Features:
* Support lists for sample_metadata and feature_metadata in Experiment.__init__()

Bug Fixes:
* Raise error when plotting a heatmap for an empty experiment


## Version 2024.8.25
New features:
* Add CorrelationExperiment class for working with correlation matrices and showing significance in heatmap
Other changes:
* Update experiment classes to provide the _get_abundance_info() method for the interactive heatmap (instead of being produced by the heatmap() method). This allows experiment class specific information to be shown in the heatmap abundance field when clicking on a feature/sample.


## Version 2024.5.30
add mRNAExperiment class for handling rna-seq data. interactive heatmap gene information is via the rna_calour module using Harmonizome server (https://maayanlab.cloud/Harmonizome)


## Version 2024.5.16
Bug Fixes:
* update diff_abundance() to work with numeric columns (previously raised an exception)


## Version 2023.4.22
Bug Fixes:
* update the Experiment.plot() function so works also with matplotlib > 3.7


## Version 2022.9.8
Other changes:
* Add type hints to function return values
* Create Experiment.info dict and populate with md5s if not provided when creating a new experiment


Other changes:
* Add type hints to function return values
* Create Experiment.info dict and populate with md5s if not provided when creating a new experiment


## Version 2022.7.1
Incompatible changes:
* Change default join_metadata_fields() inplace parameter to False
* In plot_diff_abundance_enrichment(), plot_enrichment(), Replaced enriched_exp_color parameter with labels_kwargs, numbers_kwargs, to enable better control of the barplot labels


Bug Fixes:
* Fix join_metadata_fields() to use axis='s' by default
* Fix join_experiments() to update exp.info['sample_metadata_md5'] and exp.info['data_md5']
* Fix join_experiments() to make field parameter optional, enable joining when field already exists in the experiment, and update the doc
* Fix join_experiments_featurewise() to make field parameter optional, enable joining when field already exists in the experiment, and update the doc
* Fix join_metadata() to use axis='s' by default
* Remove normalization check from filter_by_data()
* Fix heatmap() to copy the colormap to avoid matplotlib depracation warning (modifying the state of a globally registered colormap)
* Fix experiment read functions to show by default only the summary and first 5 samples without data/without metadata


## Version 2020.8.6
Incompatible changes:
* Change random_seed to work with numpy.random.default_rng. This may cause different random numbers compared to the old versions using numpy.random.seed().
* Change parameter names in some functions
* Rename filter_abundance() to filter_sum(abundance)
* Other backwards incompatible function API changes and code refactoring.

New features:
* Add RatioExperiment for working with ratios between two groups of features
* Add random_seed option to tranforming.permute_data()
* Add bad_color parameter to heatmap() and derivative functions
* Add more methods for MS1Experiment
* Add q-values (correted p-values) to dsfdr and derivative functions. This is manifested in a new feature_metadata field ("qval") for results of diff_abundance() / correlation()
* improved GUI for qt5 heatmap database enrichment results.
* Add `read_qiime2()` function to enable reading of qiime2 feature tables artifacts with the associated representative sequences and taxonomy artifacts (without the need to install qiime2)
* Add `Experiment.validate()`.
* Change default color scale in heatmap plot to linear scale for `Experiment` and log scale for `AmpliconExperiment` and `MS1Experiment`.
* Move to pytest for unit tests and doctests.
* Add new mechanism to register a function to a class as a method automatically. In order for a function to be registerred to a class, it must be a public function and has type hint of the class type for its first function parameter and return value.
* Clean and improve API documentation.

Other changes:
* make scikit-bio an optional dependency (needed only when processing dendrograms)


## Version 2019.5.1
* Add `reverse` parameter to the sorting functions.
* Fix minor documentation formatting issues
* Update installation instruction with conda install from conda-forge
* Change the column names added to `Experiment.feature_metadata` after running `Experiment.correlation` or `Experiment.diff_abundance`


## Version 2018.10.1
* Add notebook tutorial for `calour.training` module for classification and regression.
* Add notebook tutorial for metabolome data analysis
* Add plot functions in `calour.training` module
* Fix a bug in `Expriment.aggregate_by_metadata` when the number in the data table is overflow the int type.
* Add CONTRIBUTING.md as guidelines


## Version 2018.5.2
* Add export_html() function to save heatmap as an interactive html heatmap


## Version 2018.5.1
* In `calour.training` module, added functions to do regression and classification and to visualize their results. `SortedStratifiedKFold` and `RepeatedSortedStratifiedKFold` are aslo added for stratified cross validation for regression. They are recommended.
