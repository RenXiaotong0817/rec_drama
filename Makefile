.PHONY: seed pipeline publish build run demo smoke verify release rollback ci load-test train evaluate gate rank-train rank-export canary-drill compose

DT ?= 20261203
PORT ?= 8080
CI_PORT ?= 18080
LOAD_URL ?= http://127.0.0.1:$(PORT)/api/v1/recommend
LOAD_REQUESTS ?= 100
LOAD_CONCURRENCY ?= 10
LOAD_DURATION ?= 0
TRAIN_DATA ?= data/seed
WAREHOUSE_DIR ?= data/warehouse
TRAIN_DT ?= $(DT)
MODEL_VERSION ?= baseline-$(DT)
SEED_MODEL_DIR ?= data/seed/models
MODEL_OUT ?= $(SEED_MODEL_DIR)/$(MODEL_VERSION).json
METRICS_OUT ?= $(WAREHOUSE_DIR)/metrics/$(MODEL_VERSION)-$(TRAIN_DT).json
GATE_OUT ?= $(WAREHOUSE_DIR)/metrics/$(MODEL_VERSION)-$(TRAIN_DT).gate.json
TRAIN_EPOCHS ?= 3
FEATURE_DIM ?= 8192
SEED_MODEL_VERSION ?= seed-online-$(DT)
SEED_MODEL_OUT ?= $(SEED_MODEL_DIR)/$(SEED_MODEL_VERSION).json
RANK_MODEL_OUT ?= $(SEED_MODEL_DIR)/rank_model.json
DECISION_MODEL_OUT ?= $(SEED_MODEL_DIR)/decision_model.json

seed:
	python3 scripts/generate_seed.py

pipeline:
	python3 offline/local_pipeline.py --dt $(DT)

publish:
	python3 nearline/publish_local.py --version demo-$(DT) --dt $(DT)

build:
	bash scripts/build.sh

run:
	SERVER_PORT=$(PORT) REC_DATA_DIR=$(CURDIR)/data/seed \
	REC_ARTIFACTS_DIR=$(CURDIR)/artifacts \
	REC_EXPERIMENT_CONFIG=$(CURDIR)/conf/local/exp_layers.yaml \
	online/rec-server/build/install/rec-server/bin/rec-server \
	--spring.config.additional-location=$(CURDIR)/conf/local/

demo:
	DT=$(DT) SERVER_PORT=$(PORT) bash scripts/demo.sh

smoke:
	SERVER_PORT=$(PORT) bash scripts/smoke.sh

verify:
	python3 scripts/check_env.py
	python3 scripts/verify_contracts.py --dt $(DT)

release:
	bash scripts/release.sh --dt $(DT) --version release-$(DT)

rollback:
	bash scripts/rollback.sh

ci:
	DT=$(DT) SERVER_PORT=$(CI_PORT) REC_TRAIN_MODEL=1 bash scripts/ci_smoke.sh

load-test:
	mkdir -p data/load-tests
	python3 scripts/load_test.py \
		--url $(LOAD_URL) \
		--requests $(LOAD_REQUESTS) \
		--concurrency $(LOAD_CONCURRENCY) \
		--duration $(LOAD_DURATION) \
		--output data/load-tests/latest.json

train:
	python3 train/train_baseline.py \
		--data-dir $(TRAIN_DATA) \
		--warehouse-dir $(WAREHOUSE_DIR) \
		--dt $(TRAIN_DT) \
		--model-version $(MODEL_VERSION) \
		--model-out $(MODEL_OUT) \
		--epochs $(TRAIN_EPOCHS) \
		--feature-dim $(FEATURE_DIM)

evaluate:
	python3 train/evaluate.py \
		--data-dir $(TRAIN_DATA) \
		--warehouse-dir $(WAREHOUSE_DIR) \
		--dt $(TRAIN_DT) \
		--model $(MODEL_OUT) \
		--split test \
		--out $(METRICS_OUT)

gate:
	python3 train/publish_gate.py \
		--metrics $(METRICS_OUT) \
		--split test \
		--out $(GATE_OUT)

rank-train:
	python3 train/train_baseline.py \
		--data-dir data/seed \
		--warehouse-dir data/warehouse \
		--dt $(DT) \
		--model-version $(SEED_MODEL_VERSION) \
		--model-out $(SEED_MODEL_OUT) \
		--epochs $(TRAIN_EPOCHS) \
		--feature-dim $(FEATURE_DIM)

rank-export:
	python3 train/export_rank_model.py \
		--model $(SEED_MODEL_OUT) \
		--warehouse-dir data/warehouse \
		--dt $(DT) \
		--out $(RANK_MODEL_OUT) \
		--serving-model-version $(SEED_MODEL_VERSION)

canary-drill:
	bash scripts/canary_drill.sh

compose:
	cd deploy/compose && docker compose up --build
