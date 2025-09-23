ROOT_DIR := $(shell pwd)
HOSTNAME := $(shell hostname)

PYTHON := $(shell which python) # set to active venv
LOG_DIR := $(ROOT_DIR)/.dump
OUTPUT_DIR := $(ROOT_DIR)/outputs



MODEL ?= google/gemma-7b-it#meta-llama/Meta-Llama-3-8B-Instruct
MODEL_ID := $(firstword $(subst /, ,$(MODEL)))
DATASET_NAME ?= asset


# Include config depending on environment
# Pick automatically by hostname, or override with ENV var
CONFIG ?= local
-include config.$(CONFIG).mk


init_dirs: clean
	mkdir -p "$(OUTPUT_DIR)"
	mkdir -p "$(LOG_DIR)"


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


quoref_qa: #quoref_preprocessing
	@echo "Running QA with model: $(MODEL_ID)"
	$(PYTHON) -m qa.run_prompting --input_json "$(ROOT_DIR)/data/quoref/eval.json" \
		--model_name "$(MODEL)" \
		--output_json "$(OUTPUT_DIR)/$(MODEL_ID)_quoref_answers.json" > $(LOG_DIR)/qrp.log 2> $(LOG_DIR)/qrp.err

quoref_bin_eval: #find $(OUTPUT_DIR) -type f -name "*bins*" | xargs -I {} rm -rf {}
	@echo "Creating Plot for Accuracy per Bin: $(MODEL_ID)"
	$(PYTHON) -m evaluations.qa_bin_eval --input_path "$(OUTPUT_DIR)/$(MODEL_ID)_quoref_answers.json"  \
		--output_dir  "$(OUTPUT_DIR)/$(MODEL_ID)_outputs" \
		--text_field "question" \
		--n_bins 6 \
		--title "$(MODEL_ID) Quoref" > $(LOG_DIR)/eqbe.log 2> $(LOG_DIR)/eqbe.err \
		--model_name $(MODEL_ID) \
		--just_dlt True \
		--auto_ylim True


quoref_bin_entropy:
	@echo "Creating Plot for Entropy per Bin: $(MODEL_ID)"
	find $(OUTPUT_DIR) -type f -name "*bins*" | xargs -I {} rm -rf {}
	$(PYTHON) -m evaluations.qa_bin_entropy --input_path "$(OUTPUT_DIR)/$(MODEL_ID)_quoref_answers.json"  \
		--output_dir  "$(OUTPUT_DIR)" \
		--text_field "question" \
		--n_bins 20 \
		--title "$(MODEL_ID) Quoref" > $(LOG_DIR)/eqben.log 2> $(LOG_DIR)/eqben.err


quoref_bin_perplexity: quoref_qa
	@echo "Creating Plot for Perplexity per Bin: $(MODEL_ID)"
	find $(OUTPUT_DIR) -type f -name "*bins*" | xargs -I {} rm -rf {}
	$(PYTHON) -m evaluations.qa_bin_perplexity --input_path "$(OUTPUT_DIR)/quoref_answers.json"  \
		--output_dir  "$(OUTPUT_DIR)" \
		--text_field "question" \
		--n_bins 20 \
		--title "$(MODEL_ID) Quoref" > $(LOG_DIR)/eqben.log 2> $(LOG_DIR)/eqben.err


srl_qa: srl_preprocessing
	@echo "Running SRL QA with model: $(MODEL_ID)"
	$(PYTHON) -m qa.run_prompting --input_json "$(ROOT_DIR)/data/qasrl/eval.json" \
		--model_name "$(MODEL)" \
		--output_json "$(OUTPUT_DIR)/qasrl_answers.json" > $(LOG_DIR)/qsl.log 2> $(LOG_DIR)/qsl.err


srl_bin_eval: srl_qa
	@echo "Creating Plot for Accuracy per Bin: $(MODEL_ID)"
	find $(OUTPUT_DIR) -type f -name "*bins*" | xargs -I {} rm -rf {}
	$(PYTHON) -m evaluations.qa_bin_eval --input_path "$(OUTPUT_DIR)/qasrl_answers.json"  \
		--output_dir  "$(OUTPUT_DIR)" \
		--text_field "question" \
		--title "$(MODEL_ID) QASRL" > $(LOG_DIR)/eqsrl.log 2> $(LOG_DIR)/eqsrl.err


srl_bin_entropy: srl_qa
	@echo "Creating SRL Plot for Accuracy per Bin: $(MODEL_ID)"
	find $(OUTPUT_DIR) -type f -name "*bins*" | xargs -I {} rm -rf {}
	$(PYTHON) -m evaluations.qa_bin_entropy --input_path "$(OUTPUT_DIR)/qasrl_answers.json"  \
		--output_dir  "$(OUTPUT_DIR)" \
		--text_field "question" \
		--title "$(MODEL_ID) QASRL" > $(LOG_DIR)/eqsrl.log 2> $(LOG_DIR)/eqsrl.err


# should we combine context
default: all


clean:
	find . -type d -name "*__pycache__*" | xargs -I {} rm -rf {}
	find $(ROOT_DIR)/data -type f -name "*.json" | xargs -I {} rm -rf {}
	rm -rf *.png *.pdf *.err *.log
	rm -rf $(LOG_DIR)
	rm -rf $(OUTPUT_DIR)

# TODO: Threshold max new tokens to answer length distribution
# TODO: SyntaxGym Surprisal Evaluation -
# Estimate Correlation between Suprisal & Metric Score
# Estimate Surprisal at Critical Region
# Implement F-1 Score Analysis
# Bound complexity plots to ylimits
# Look at examples that shift bins relative to metrics
# Plot Ht vs sentence length vs metric (for a given example - based on DLT complexity ranking)
# Averaging may reduce localized effects