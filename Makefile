ROOT_DIR := $(shell pwd)
export OMP_NUM_THREADS := $(shell expr $(shell nproc) / 2)
export CUDA_VISIBLE_DEVICES := $(shell seq -s, 0 $(shell nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | awk '{print $$1 - 1}'))


OUTPUT_DIR := $(ROOT_DIR)/outputs
LOG_DIR := $(ROOT_DIR)/logs

DATASET_NAME ?= asset
MODEL ?= meta-llama/Meta-Llama-3-8B-Instruct
MODEL_ID := $(firstword $(subst /, ,$(MODEL)))


PYTHON := $(shell which python) # set to active venv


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


quoref_qa: quoref_preprocessing
	@echo "Running QA with model: $(MODEL_ID)"
	$(PYTHON) -m qa.run_prompting --input_json "$(ROOT_DIR)/data/quoref/eval.json" \
		--model_name "$(MODEL)" \
		--output_json "$(OUTPUT_DIR)/quoref_answers.json" > $(LOG_DIR)/qrp.log 2> $(LOG_DIR)/qrp.err

quoref_bin_eval: 
	@echo "Creating Plot for Accuracy per Bin: $(MODEL_ID)"
	find $(OUTPUT_DIR) -type f -name "*bins*" | xargs -I {} rm -rf {}
	$(PYTHON) -m evaluations.qa_bin_eval --input_path "$(OUTPUT_DIR)/quoref_answers.json"  \
		--output_dir  "$(OUTPUT_DIR)" \
		--text_field "question" \
		--title "$(MODEL_ID) Quoref" > $(LOG_DIR)/eqbe.log 2> $(LOG_DIR)/eqbe.err


quoref_bin_entropy: 
	@echo "Creating Plot for Accuracy per Bin: $(MODEL_ID)"
	find $(OUTPUT_DIR) -type f -name "*bins*" | xargs -I {} rm -rf {}
	$(PYTHON) -m evaluations.qa_bin_entropy --input_path "$(OUTPUT_DIR)/quoref_answers.json"  \
		--output_dir  "$(OUTPUT_DIR)" \
		--text_field "question" \
		--title "$(MODEL_ID) Quoref" > $(LOG_DIR)/eqben.log 2> $(LOG_DIR)/eqben.err


# should we combine context
default: all


clean:
	find . -type d -name "*__pycache__*" | xargs -I {} rm -rf {}
	find $(ROOT_DIR)/data -type f -name "*.json" | xargs -I {} rm -rf {}
	rm -rf *.png *.pdf *.err *.log
	rm -rf $(LOG_DIR)
	rm -rf $(OUTPUT_DIR)

# TODO: CO-Reference and SRL-QA on syntactically complex bins per metric