ROOT_DIR := $(shell pwd)
HOSTNAME := $(shell hostname)

PYTHON := $(shell which python) # set to active venv
LOG_DIR := $(ROOT_DIR)/.dump
OUTPUT_DIR := $(ROOT_DIR)/outputs
ARCHIVED_OUTPUT_DIR := $(ROOT_DIR)/legacy/outputs
EXPERIMENT_INPUT_DIR ?= $(OUTPUT_DIR)

#supergpqa mmlu quoref cola drop gsm8k sciqa


MODEL ?= Qwen/Qwen2.5-7B-Instruct
MODEL_ID := $(firstword $(subst /, ,$(MODEL)))
DATASET_NAME ?= sciqa
MODEL_LC := $(shell echo $(MODEL) | tr '[:upper:]' '[:lower:]')
ALIGNMENT := $(if $(findstring instruct,$(MODEL_LC)),instruct,base)


# Include config depending on environment
# Pick automatically by hostname, or override with ENV var
CONFIG ?= local
-include config.$(CONFIG).mk


init_dirs:
	mkdir -p "$(OUTPUT_DIR)"
	mkdir -p "$(LOG_DIR)"

ANSWER_DIR ?= chatjson
ANSWER_ARCHIVE ?= chatjson.tar.gz

.PHONY: answer_bundle prepare_answer_bundle paper paper-lrt paper-length-plots paper-simplification paper-surprisal paper-controls paper-token-lengths paper-slopes paper-accuracy
answer_bundle:
	@if [ ! -d "$(ANSWER_DIR)" ] && [ ! -f "$(ANSWER_ARCHIVE)" ]; then \
		printf 'Error: answer directory "%s" and archive "%s" are missing.\n' "$(ANSWER_DIR)" "$(ANSWER_ARCHIVE)" >&2; \
		exit 1; \
	fi
	$(PYTHON) -m reproduction.answer_bundle --archive "$(ANSWER_ARCHIVE)" --answers-dir "$(ANSWER_DIR)"

prepare_answer_bundle:
	@if [ ! -d "$(ANSWER_DIR)" ]; then \
		$(MAKE) answer_bundle; \
	fi

paper paper-lrt paper-length-plots paper-surprisal paper-slopes paper-accuracy: prepare_answer_bundle

paper:
	$(MAKE) paper-length-plots paper-simplification paper-controls paper-token-lengths paper-surprisal paper-slopes paper-accuracy

paper-lrt:
	MPLBACKEND=Agg $(PYTHON) -m reproduction.length_control --plots --answers-dir "$(ANSWER_DIR)"

paper-simplification:
	MPLBACKEND=Agg $(PYTHON) -m reproduction.paper_figures simplification

paper-surprisal:
	MPLBACKEND=Agg $(PYTHON) -m reproduction.paper_figures surprisal --answers-dir "$(ANSWER_DIR)"

paper-controls:
	MPLBACKEND=Agg $(PYTHON) -m reproduction.paper_figures controls

paper-length-plots:
	MPLBACKEND=Agg $(PYTHON) -m reproduction.paper_figures length-plots --answers-dir "$(ANSWER_DIR)"

paper-token-lengths:
	MPLBACKEND=Agg $(PYTHON) -m reproduction.paper_figures token-lengths

paper-slopes:
	MPLBACKEND=Agg $(PYTHON) -m reproduction.paper_figures slopes --answers-dir "$(ANSWER_DIR)"

paper-accuracy:
	MPLBACKEND=Agg $(PYTHON) -m reproduction.accuracy --answers-dir "$(ANSWER_DIR)"


dlt_cefr_eval: init_dirs
	@echo "Generating DLT vs CEFR Stratification"
	$(PYTHON) -m evaluations.cefr_ranking --dataset_split "train" \
		--plot_file "$(OUTPUT_DIR)/dlt_cefr.pdf" > $(LOG_DIR)/ecr.log 2> $(LOG_DIR)/ecr.err
	@convert "$(OUTPUT_DIR)/dlt_cefr.pdf" "$(ROOT_DIR)/temp.png"
	@open "$(ROOT_DIR)/temp.png" &


wikiauto_eval: init_dirs
	@echo "Generating Evaluations on WikiAuto Dataset"
	PLOT_FILE="$(OUTPUT_DIR)/wa_eval.pdf"; \
	$(PYTHON) -m evaluations.wikiauto --split "train" \
		--plot_file "$$PLOT_FILE" > $(LOG_DIR)/ewa.log 2> $(LOG_DIR)/ewa.err; \
	convert "$$PLOT_FILE" "$(ROOT_DIR)/temp.png"; \
	open "$(ROOT_DIR)/temp.png" &


asset_eval: init_dirs
	@echo "Generating Evaluations on ASSET Dataset"
	PLOT_FILE="$(OUTPUT_DIR)/asset_eval.pdf"; \
	$(PYTHON) -m evaluations.asset --split "train" \
		--plot_file "$$PLOT_FILE" > $(LOG_DIR)/eas.log 2> $(LOG_DIR)/eas.err; \
	convert "$$PLOT_FILE" "$(ROOT_DIR)/temp.png"; \
	& open "$(ROOT_DIR)/temp.png" 


dlt_vs_length:
	@echo "Comparing DLT To Length"
	$(PYTHON) -m evaluations.dlt_vs_length --split "train" > $(LOG_DIR)/edvl.log 2> $(LOG_DIR)/edvl.err; \

# helper functions for preloading HF datasets and splits
benchmark: init_dirs
	@echo "Evaluating all Metrics"
	$(PYTHON) -m evaluations.benchmark_syntactic_metrics --dataset_name "$(DATASET_NAME)" \
		--plot_file "$(OUTPUT_DIR)/$(DATASET_NAME)_metrics_correlation.pdf" \
		--output_csv "$(OUTPUT_DIR)/$(DATASET_NAME)_metrics_correlation.csv" \
		--split "validation" > $(LOG_DIR)/all.log 2> $(LOG_DIR)/all.err
		
	exit

benchmark_plots_only: init_dirs
	$(PYTHON) -m evaluations.benchmark_plotting_only --input_csv "$(EXPERIMENT_INPUT_DIR)/$(DATASET_NAME)_metrics_correlation.csv" \
	--delta_output_path "$(OUTPUT_DIR)/$(DATASET_NAME)_metrics_correlation_deltas.pdf" \
	--correlation_output_path "$(OUTPUT_DIR)/$(DATASET_NAME)_metrics_correlation.pdf" \
	--dataset_name $(DATASET_NAME)


multisim_results: init_dirs
	$(PYTHON) -m evaluations.multisim_results_breakdown  --csv_path "$(or $(wildcard $(EXPERIMENT_INPUT_DIR)/multisim_metrics_correlation.csv),$(ARCHIVED_OUTPUT_DIR)/multisim_metrics_correlation.csv)"


compute_CEFR_complexities_cg:
	$(PYTHON) -m evaluations.CEFR_complexity_metric_eval.compute_complexity_scores \
	--infile_path "evaluations/CEFR_complexity_metric_eval/combined_filtered_CEFR_sentences.json" \
	--outfile_path "evaluations/CEFR_complexity_metric_eval/length_scored_sentences.json" \
	--complexity_metric "length"


quoref_preprocessing: init_dirs
	@echo "Preprocessing allenai/quoref"
	$(PYTHON) -m data.preprocessing.quoref --outfname "$(ROOT_DIR)/data/quoref/eval.json" \
		--split "validation" > $(LOG_DIR)/dpq.log 2> $(LOG_DIR)/dpq.err


srl_preprocessing: init_dirs
	@echo "Preprocessing biu-nlp/qa_srl2020"
	$(PYTHON) -m data.preprocessing.qasrl --outfname "$(ROOT_DIR)/data/qasrl/eval.json" \
		--split "validation" > $(LOG_DIR)/dpqs.log 2> $(LOG_DIR)/dpqs.err

dataset_preprocessing: init_dirs
	@echo "Preprocessing $(DATASET_NAME)"
	$(PYTHON) -m data.preprocessing.$(DATASET_NAME) --outfname "$(ROOT_DIR)/data/$(DATASET_NAME)/eval.json" \
	--split "train" > $(LOG_DIR)/dpqs.log 2> $(LOG_DIR)/dpqs.err



base_qa: init_dirs
	@echo "Running QA with model: $(MODEL_ID)"
	$(PYTHON) -m base_qa.run_prompting --input_json "$(ROOT_DIR)/data/$(DATASET_NAME)/eval.json" \
		--model_name "$(MODEL)" \
		--output_json "$(OUTPUT_DIR)/$(MODEL_ID)_$(ALIGNMENT)_$(DATASET_NAME)_answers.json" > \
		$(LOG_DIR)/$(ALIGNMENT)_$(DATASET_NAME)_brp.log 2> $(LOG_DIR)/$(ALIGNMENT)_$(DATASET_NAME)_brp.err


instruct_qa: init_dirs
	@echo "Running QA with model: $(MODEL_ID)"
	$(PYTHON) -m qa.run_prompting --input_json "$(ROOT_DIR)/data/$(DATASET_NAME)/eval.json" \
		--model_name "$(MODEL)" \
		--output_json "$(OUTPUT_DIR)/$(MODEL_ID)_$(DATASET_NAME)_answers.json" > \
		$(LOG_DIR)/$(ALIGNMENT)_$(DATASET_NAME)_qrp.log 2> $(LOG_DIR)/$(ALIGNMENT)_$(DATASET_NAME)_qrp.err



batch_instruct_qa: init_dirs
	@echo "Running Instruct QA with model: $(MODEL_ID)"
	$(PYTHON) -m batched_qa.run_prompting --input_json "$(ROOT_DIR)/data/$(DATASET_NAME)/eval.json" \
		--model_name "$(MODEL)" \
		--output_json "$(OUTPUT_DIR)/$(MODEL_ID)_$(ALIGNMENT)_$(DATASET_NAME)_answers.json" \
		> $(LOG_DIR)/$(ALIGNMENT)_$(DATASET_NAME)_qrp.log 2> $(LOG_DIR)/$(ALIGNMENT)_$(DATASET_NAME)_qrp.err


batch_base_qa: init_dirs
	@echo "Running Base QA with model: $(MODEL_ID)"
	$(PYTHON) -m batched_base_qa.run_prompting --input_json "$(ROOT_DIR)/data/$(DATASET_NAME)/eval.json" \
        --model_name "$(MODEL)" \
        --output_json "$(OUTPUT_DIR)/$(MODEL_ID)_$(ALIGNMENT)_$(DATASET_NAME)_answers.json" \
        > $(LOG_DIR)/$(ALIGNMENT)_$(DATASET_NAME)_bbrp.log 2> $(LOG_DIR)/$(ALIGNMENT)_$(DATASET_NAME)_bbrp.err
		

quoref_bin_eval: init_dirs
	@echo "Creating Plot for Accuracy per Bin: $(MODEL_ID)"
	$(PYTHON) -m evaluations.qa_bin_eval_fixed --input_path "$(EXPERIMENT_INPUT_DIR)/$(MODEL_ID)_quoref_answers.json"  \
		--output_dir  "$(OUTPUT_DIR)/$(MODEL_ID)_outputs_LC" \
		--text_field "question" \
		--n_bins 6 \ > $(LOG_DIR)/eqbe.log 2> $(LOG_DIR)/eqbe.err \
		--model_name $(MODEL_ID) \
		--dataset Quoref \
		--just_dlt False \
		--auto_ylim True


stratified_entropy: init_dirs
	@echo "Stratified Entropy v Complexity analysis for $(MODEL_ID)"
	$(PYTHON) -m evaluations.rvu_analysis --input_path "$(EXPERIMENT_INPUT_DIR)/$(MODEL_ID)_$(DATASET_NAME)_answers.json" \
		--output_dir  "$(OUTPUT_DIR)" \
		--value_field "entropy" \
		--n_bins 4 > $(LOG_DIR)/eervu.log 2> $(LOG_DIR)/eervu.err

	$(PYTHON) -m evaluations.rvu_plots --csv_path "$(OUTPUT_DIR)/rvsu_diffs_entropy_hdr.csv" \
		--value_field "entropy" \
		--output_dir  "$(OUTPUT_DIR)" \
		--plot_filename "$(MODEL_ID)_rvs_entropy.pdf" > $(LOG_DIR)/eep.log 2> $(LOG_DIR)/eep.err


stratified_surprisal: init_dirs
	@echo "Stratified Surprisal v Complexity analysis for $(MODEL_ID)"
	$(PYTHON) -m evaluations.rvu_analysis --input_path "$(EXPERIMENT_INPUT_DIR)/$(MODEL_ID)_$(DATASET_NAME)_answers.json" \
		--output_dir  "$(OUTPUT_DIR)" \
		--value_field "surprisal" \
		--n_bins 4 > $(LOG_DIR)/eervus.log 2> $(LOG_DIR)/eervus.err

	$(PYTHON) -m evaluations.rvu_plots --csv_path "$(OUTPUT_DIR)/rvsu_diffs_surprisal_hdr.csv" \
		--output_dir  "$(OUTPUT_DIR)" \
		--value_field "surprisal" \
		--plot_filename "$(MODEL_ID)_rvs_surprisal.pdf" > $(LOG_DIR)/eeps.log 2> $(LOG_DIR)/eeps.err


quoref_bin_entropy: init_dirs
	@echo "Creating Plot for Entropy per Bin: $(MODEL_ID)"
	find $(OUTPUT_DIR) -type f -name "*bins*" | xargs -I {} rm -rf {}
	$(PYTHON) -m evaluations.qa_bin_entropy --input_path "$(EXPERIMENT_INPUT_DIR)/$(MODEL_ID)_quoref_answers.json"  \
		--output_dir  "$(OUTPUT_DIR)" \
		--text_field "question" \
		--n_bins 8 \
		--title "$(MODEL_ID) Quoref" > $(LOG_DIR)/eqben.log 2> $(LOG_DIR)/eqben.err



srl_bin_eval: init_dirs
	@echo "Creating Plot for Accuracy per Bin: $(MODEL_ID)"
	find $(OUTPUT_DIR) -type f -name "*bins*" | xargs -I {} rm -rf {}
	$(PYTHON) -m evaluations.qa_bin_eval --input_path "$(EXPERIMENT_INPUT_DIR)/qasrl_answers.json"  \
		--output_dir  "$(OUTPUT_DIR)" \
		--text_field "question" \
		--title "$(MODEL_ID) QASRL" > $(LOG_DIR)/eqsrl.log 2> $(LOG_DIR)/eqsrl.err


srl_bin_entropy: init_dirs
	@echo "Creating SRL Plot for Accuracy per Bin: $(MODEL_ID)"
	find $(OUTPUT_DIR) -type f -name "*bins*" | xargs -I {} rm -rf {}
	$(PYTHON) -m evaluations.qa_bin_entropy --input_path "$(EXPERIMENT_INPUT_DIR)/qasrl_answers.json"  \
		--output_dir  "$(OUTPUT_DIR)" \
		--text_field "question" \
		--title "$(MODEL_ID) QASRL" > $(LOG_DIR)/eqsrl.log 2> $(LOG_DIR)/eqsrl.err

complexity_skew: init_dirs
	@echo "Distribution Skew Analysis for $(DATASET_NAME)"
	$(PYTHON) -m utils.complexity_distributions --input_path "$(EXPERIMENT_INPUT_DIR)/$(MODEL_ID)_$(DATASET_NAME)_answers.json"  \
		--output_dir  "$(OUTPUT_DIR)" \
		--model_name "$(MODEL_ID)" \
		--plot_filename "$(DATASET_NAME)_complexity_distributions.pdf" \
		--stats_filename "$(DATASET_NAME)_complexity_stats.csv" > $(LOG_DIR)/ucd.log 2> $(LOG_DIR)/ucd.err

entropy_complexity_tradeoff: init_dirs
	@echo "Entropy Tradeoff Analysis for $(MODEL_ID)"
	$(PYTHON) -m utils.complexity_tradeoff --input_path "$(EXPERIMENT_INPUT_DIR)/$(MODEL_ID)_$(DATASET_NAME)_answers.json" \
		--stats_path "$(OUTPUT_DIR)/$(DATASET_NAME)_$(MODEL_ID)_entropy_complexity.csv" \
		--target_metric "entropy" \
		--hdr_coverage 0.38 \
		--model_name "$(MODEL_ID)" \
		--output_path "$(OUTPUT_DIR)/$(DATASET_NAME)_$(MODEL_ID)_entropy_complexity.pdf" > $(LOG_DIR)/uect.log 2> $(LOG_DIR)/uect.err


surprisal_complexity_tradeoff: init_dirs
	mkdir -p "results_$(DATASET_NAME)"
	@echo "Surprisal Tradeoff Analysis for $(MODEL_ID)"
	$(PYTHON) -m utils.complexity_tradeoff --input_path "$(EXPERIMENT_INPUT_DIR)/$(MODEL_ID)_$(DATASET_NAME)_answers.json" \
		--stats_path "results_$(DATASET_NAME)/$(DATASET_NAME)_$(MODEL_ID)_surprisal_complexity.csv" \
		--target_metric "surprisal" \
		--hdr_coverage 0.38 \
		--model_name "$(MODEL_ID)" \
		--output_path "results_$(DATASET_NAME)/$(DATASET_NAME)_$(MODEL_ID)_surprisal_complexity.pdf" > $(LOG_DIR)/usct.log 2> $(LOG_DIR)/usct.err


slope_intercept_plots: init_dirs
	$(PYTHON) -m utils.plot_slopes_and_intercepts --output_dir "$(EXPERIMENT_INPUT_DIR)" \
	--datasets ["squad"] \
	--target_metric "surprisal" > $(LOG_DIR)/slint.log 2> $(LOG_DIR)/slint.err \
	--lexical_filtering True



mcq_eval: init_dirs # generate box plots
	@echo "Generating Box Plots for $(MODEL_ID) in $(OUTPUT_DIR)"
	$(PYTHON) -m evaluations.mcqa_rvu_accuracy --input_path "$(EXPERIMENT_INPUT_DIR)/$(MODEL_ID)_$(ALIGNMENT)_$(DATASET_NAME)_answers.json" \
		--model_name "$(MODEL_ID)" \
		--top_p 0.20 \
		--output_dir "$(OUTPUT_DIR)" > $(LOG_DIR)/era.log 2> $(LOG_DIR)/era.err

	$(PYTHON) -m utils.plot_mcqa_results --csv_path "$(OUTPUT_DIR)/$(MODEL_ID)_hard_vs_random_summary.csv" \
		--output_path "$(OUTPUT_DIR)/$(MODEL_ID)_mcqa_boxplot.pdf" > $(LOG_DIR)/pmr.log 2> $(LOG_DIR)/pmr.err




gsm8k_eval: init_dirs # generate box plots
	@echo "Generating Box Plots for $(MODEL_ID) in $(OUTPUT_DIR)"
	$(PYTHON) -m evaluations.gsm8k_rvu_accuracy --model_answers_path "$(EXPERIMENT_INPUT_DIR)/$(MODEL_ID)_$(ALIGNMENT)_$(DATASET_NAME)_answers.json" \
		--dataset_path "$(ROOT_DIR)/data/$(DATASET_NAME)/eval.json" \
		--model_name "$(MODEL_ID)" \
		--top_p 0.20 \
		--output_dir "$(OUTPUT_DIR)" > $(LOG_DIR)/era.log 2> $(LOG_DIR)/era.err

	$(PYTHON) -m utils.plot_mcqa_results --csv_path "$(OUTPUT_DIR)/$(MODEL_ID)_hard_vs_random_summary.csv" \
		--output_path "$(OUTPUT_DIR)/$(MODEL_ID)_mcqa_boxplot.pdf" > $(LOG_DIR)/pmr.log 2> $(LOG_DIR)/pmr.err


sensitivity_eval: init_dirs
	@echo "Generating Sensitivity Analysis for $(MODEL_ID) in $(OUTPUT_DIR)"
	$(PYTHON) -m utils.compute_dlt_slopes \
		--base_json "$(EXPERIMENT_INPUT_DIR)/$(MODEL_ID)_base_$(DATASET_NAME)_answers.json" \
		--instruct_json "$(EXPERIMENT_INPUT_DIR)/$(MODEL_ID)_instruct_$(DATASET_NAME)_answers.json" \
		--model_name "$(MODEL_ID)" \
		--output_csv "$(OUTPUT_DIR)/$(DATASET_NAME)_$(MODEL_ID)_base_instruct_slopes.csv" \
		--output_dir "$(OUTPUT_DIR)/$(MODEL_ID)_plots_no_hdr" \
		> $(LOG_DIR)/compute_dlt_slopes.log 2> $(LOG_DIR)/compute_dlt_slopes.err

	$(PYTHON) -m utils.surprisal_alignment_dist \
		--base_json "$(EXPERIMENT_INPUT_DIR)/$(MODEL_ID)_base_$(DATASET_NAME)_answers.json" \
		--instruct_json "$(EXPERIMENT_INPUT_DIR)/$(MODEL_ID)_instruct_$(DATASET_NAME)_answers.json" \
		--output_dir "$(OUTPUT_DIR)/$(MODEL_ID)_surprisal" \
		--plot_filename "$(MODEL_ID)_surprisal_dist.pdf" \
		--stats_filename "$(MODEL_ID)_surprisal_stats.csv" \
		> $(LOG_DIR)/surprisal_alignment_dist.log 2> $(LOG_DIR)/surprisal_alignment_dist.err


dual_space_plots_base_vs_instruct: init_dirs
	@echo "Generating Dual Space Plots for Base vs Instruct Models: $(MODEL_ID)"
	$(PYTHON) -m utils.dual_space_rlhf --dir_path "$(EXPERIMENT_INPUT_DIR)/$(DATASET_NAME)_dual_space" \
		--output_path "$(OUTPUT_DIR)/$(DATASET_NAME)_dual_space_base_instruct.pdf" > $(LOG_DIR)/dspbi.log 2> $(LOG_DIR)/dspbi.err


# model_dataset_lrt_analysis:
# 	$(PYTHON) -m evaluations.hierarchical_length_control \
# 	--input_path outputs/$(MODEL_ID)_$(DATASET_NAME)_answers.json \
# 	--df_output_dir "outputs/appendix_lrt_results" \
# 	--lr_stats_dir "outputs/appendix_lr_stats" \
# 	--model_id $(MODEL_ID) \
# 	--dataset $(DATASET_NAME) \
# 	--model_name $(MODEL) \
# 	--lace_metric "lace_full" \
# 	--is_freeform True

# model_dataset_lrt_analysis_new:
# 	$(PYTHON) -m evaluations.hierarchical_length_control_new \
# 	--input_path outputs/$(MODEL_ID)_$(DATASET_NAME)_answers.json \
# 	--df_output_dir "outputs/lrt_results" \
# 	--lr_stats_dir "outputs/lr_stats" \
# 	--model_id $(MODEL_ID) \
# 	--dataset $(DATASET_NAME) \
# 	--model_name $(MODEL) \
# 	--lace_metric "lace_core" \
# 	--is_numeric True \
# 	--is_freeform True \
# 	--freeform_f1_threshold 1.0


model_dataset_lrt_analysis_v2: init_dirs
	$(PYTHON) -m evaluations.hierarchical_length_control_v2 \
	--input_path "$(EXPERIMENT_INPUT_DIR)/$(MODEL_ID)_$(DATASET_NAME)_answers.json" \
	--df_output_dir "$(OUTPUT_DIR)/appendix_lrt_results" \
	--lr_stats_dir "$(OUTPUT_DIR)/appendix_lr_stats" \
	--model_id $(MODEL_ID) \
	--dataset $(DATASET_NAME) \
	--model_name $(MODEL) \
	--lace_metric "lace_core" \
	--is_numeric True \
	--is_freeform True \
	--freeform_f1_threshold 1.0
	


plot_lrt: init_dirs

	$(PYTHON) -m utils.combine_lrt_files \
	--file_type "coefficient" \
	--dir_name "$(EXPERIMENT_INPUT_DIR)/appendix_lrt_results" \
	--outfile_path "$(OUTPUT_DIR)/appendix_coefficient_data.csv"

	$(PYTHON) -m utils.combine_lrt_files \
	--file_type "lr_stat" \
	--dir_name "$(EXPERIMENT_INPUT_DIR)/appendix_lr_stats" \
	--outfile_path "$(OUTPUT_DIR)/appendix_lr_statistics_data.csv"

	$(PYTHON) -m utils.coef_plots \
	--csv_path "$(OUTPUT_DIR)/appendix_coefficient_data.csv" \
	--outfile_path "appendix_coefficient_plot.pdf" \
	--output_dir "$(OUTPUT_DIR)"

	$(PYTHON) -m utils.lrt_plot \
	--csv_path "$(OUTPUT_DIR)/appendix_lr_statistics_data.csv" \
	--output_name "$(OUTPUT_DIR)/appendix_lrt_plot.pdf"


get_table_values:
	$(PYTHON) -m utils.automatic_table_vals --results_type "main_paper" \
	--model_name "LLaMA-3-8B" \
	--coef_csv_path "$(ARCHIVED_OUTPUT_DIR)/appendix_coefficient_data_main.csv" \
	--lr_stats_path "$(ARCHIVED_OUTPUT_DIR)/appendix_lr_statistics_data_main.csv"



analysis_pipeline: surprisal_complexity_tradeoff
#nalysis_pipeline: stratified_entropy
# should we combine context
default: all


.PHONY: clean
clean:
	rm -rf -- build/paper
