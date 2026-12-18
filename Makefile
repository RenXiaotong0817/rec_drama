.PHONY: seed pipeline publish build run demo smoke verify release rollback ci load-test train evaluate gate rank-train rank-export canary-drill compose two-tower evaluate-recall publish-v2 gen-index mmoe go-run go-test cpp-run cpp-test parity

DT ?= 20261203
PORT ?= 8080
CI_PORT ?= 18080
JAVA_URL ?= http://127.0.0.1:8080
GO_URL ?= http://127.0.0.1:8081
CPP_URL ?= http://127.0.0.1:8082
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
TWO_TOWER_OUT ?= $(SEED_MODEL_DIR)/two_tower
TWO_TOWER_VERSION ?= two-tower-$(DT)
TWO_TOWER_DIM ?= 32
TWO_TOWER_EPOCHS ?= 3
TWO_TOWER_LR ?= 1e-3
TWO_TOWER_LOSS ?= softmax
TWO_TOWER_BATCH ?= 256
GEN_OUT ?= $(SEED_MODEL_DIR)/generative
RECALL_METRICS_OUT ?= $(WAREHOUSE_DIR)/metrics/$(TWO_TOWER_VERSION)-$(TRAIN_DT)-recall.json
V2_VERSION ?= v2-$(DT)
MMOE_OUT ?= $(SEED_MODEL_DIR)/mmoe
MMOE_VERSION ?= mmoe-$(DT)
MMOE_EXPERTS ?= 4
MMOE_VARIANT ?= mmoe
MMOE_EPOCHS ?= 30
MMOE_LR ?= 3e-3
MMOE_BATCH ?= 1024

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
	online/rec-server-java/build/install/rec-server/bin/rec-server \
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

two-tower:
	python3 train/two_tower.py \
		--data-dir data/seed \
		--warehouse-dir $(WAREHOUSE_DIR) \
		--dt $(TRAIN_DT) \
		--out-dir $(TWO_TOWER_OUT) \
		--model-version $(TWO_TOWER_VERSION) \
		--dim $(TWO_TOWER_DIM) \
		--epochs $(TWO_TOWER_EPOCHS) \
		--loss $(TWO_TOWER_LOSS) \
		--batch-size $(TWO_TOWER_BATCH) \
		--learning-rate $(TWO_TOWER_LR)

evaluate-recall:
	python3 train/evaluate_recall.py \
		--data-dir data/seed \
		--warehouse-dir $(WAREHOUSE_DIR) \
		--dt $(TRAIN_DT) \
		--item-vectors $(TWO_TOWER_OUT)/item_vectors.json \
		--user-vectors $(TWO_TOWER_OUT)/user_vectors.json \
		--out $(RECALL_METRICS_OUT) \
		--compare-genre-baseline \
		--compare-popularity-baseline

publish-v2:
	python3 nearline/publish_local.py \
		--version $(V2_VERSION) \
		--data-dir data/seed \
		--warehouse-dir $(WAREHOUSE_DIR) \
		--dt $(TRAIN_DT) \
		--rank-model $(RANK_MODEL_OUT) \
		--item-vectors $(TWO_TOWER_OUT)/item_vectors.json \
		--user-vectors $(TWO_TOWER_OUT)/user_vectors.json \
		--generative-dir $(GEN_OUT)

gen-index:
	python3 nearline/build_generative_index.py \
		--data-dir data/seed \
		--version gen-$(DT) \
		--out-dir $(GEN_OUT)

mmoe:
	python3 train/mmoe.py \
		--data-dir data/seed \
		--warehouse-dir $(WAREHOUSE_DIR) \
		--dt $(TRAIN_DT) \
		--out-dir $(MMOE_OUT) \
		--model-version $(MMOE_VERSION) \
		--experts $(MMOE_EXPERTS) \
		--variant $(MMOE_VARIANT) \
		--epochs $(MMOE_EPOCHS) \
		--batch-size $(MMOE_BATCH) \
		--learning-rate $(MMOE_LR)

canary-drill:
	bash scripts/canary_drill.sh

go-run:
	cd online/rec-server-go && go build -o bin/rec-server-go ./cmd/rec-server && \
	SERVER_PORT=$(PORT) REC_DATA_DIR=$(CURDIR)/data/seed \
	REC_ARTIFACTS_DIR=$(CURDIR)/artifacts \
	REC_EXPERIMENT_CONFIG=$(CURDIR)/conf/local/exp_layers.yaml \
	bin/rec-server-go --config $(CURDIR)/conf/local/application.yml

go-test:
	cd online/rec-server-go && go test ./...

cpp-run:
	cd online/rec-server-cpp && make -j4 && \
	SERVER_PORT=$(PORT) REC_DATA_DIR=$(CURDIR)/data/seed \
	REC_ARTIFACTS_DIR=$(CURDIR)/artifacts \
	REC_EXPERIMENT_CONFIG=$(CURDIR)/conf/local/exp_layers.yaml \
	./build/rec-server-cpp --config $(CURDIR)/conf/local/application.yml

cpp-test:
	cd online/rec-server-cpp && make test

parity:
	python3 scripts/parity_check.py --java $(JAVA_URL) --go $(GO_URL) --cpp $(CPP_URL)

compose:
	cd deploy/compose && docker compose up --build
