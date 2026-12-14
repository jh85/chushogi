CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra

SRC := src/types.cpp src/position.cpp src/sfen.cpp src/usi.cpp src/movegen.cpp src/status.cpp src/mate.cpp src/main.cpp
BIN := chushogi-gen

GAMES1 ?= /data2/cs/chu_shogi_downloader/data/games
GAMES2 ?= /data2/cs/chu_shogi_downloader/data2/games

$(BIN): $(SRC) src/types.h src/position.h src/sfen.h src/usi.h src/movegen.h src/attacks.h src/status.h src/mate.h src/usi_engine.h
	$(CXX) $(CXXFLAGS) -o $@ $(SRC)

# Static referee library with the C ABI (src/capi.h) for the chu-server.
AR ?= ar
LIBSRC := src/types.cpp src/position.cpp src/sfen.cpp src/usi.cpp src/movegen.cpp src/status.cpp src/capi.cpp
LIBOBJ := $(LIBSRC:.cpp=.o)
LIBHDR := src/types.h src/position.h src/sfen.h src/usi.h src/movegen.h src/attacks.h src/status.h src/capi.h

src/%.o: src/%.cpp $(LIBHDR)
	$(CXX) $(CXXFLAGS) -c -o $@ $<

libchushogi.a: $(LIBOBJ)
	$(AR) rcs $@ $^

# AlphaZero side: encoding inspection / MCTS / self-play binary.
AZSRC := src/types.cpp src/position.cpp src/sfen.cpp src/usi.cpp src/movegen.cpp src/status.cpp src/mate.cpp \
         src/az/encode.cpp src/az/mcts.cpp src/az/repetition_guard.cpp src/az/shallow_mate.cpp src/az/usi_mate_guard.cpp src/az/selfplay.cpp src/az/eval_client.cpp src/az/usi_mode.cpp src/az/root_audit.cpp src/az/main.cpp
AZBIN := chushogi-az

$(AZBIN): $(AZSRC) src/types.h src/position.h src/sfen.h src/usi.h src/movegen.h src/attacks.h src/status.h src/mate.h src/az/encode.h src/az/mcts.h src/az/repetition_guard.h src/az/shallow_mate.h src/az/usi_mate_guard.h src/az/selfplay.h src/az/eval_client.h src/az/usi_mode.h src/az/usi_sampling.h src/az/root_audit.h src/usi_engine.h
	$(CXX) $(CXXFLAGS) -o $@ $(AZSRC)

PYTHON ?= python3
PY ?= $(PYTHON)

az-search-value-test:
	$(CXX) $(CXXFLAGS) -o /tmp/chushogi-az-search-value-test tests/az_search_value_test.cpp $(filter-out src/az/main.cpp src/az/usi_mode.cpp src/az/selfplay.cpp src/az/eval_client.cpp,$(AZSRC))
	/tmp/chushogi-az-search-value-test

az-sampling-test:
	$(CXX) $(CXXFLAGS) -o /tmp/chushogi-az-sampling-test tests/az_sampling_test.cpp $(filter-out src/az/main.cpp src/az/usi_mode.cpp src/az/eval_client.cpp,$(AZSRC))
	/tmp/chushogi-az-sampling-test

az-usi-sampling-test: $(AZBIN)
	$(CXX) $(CXXFLAGS) -o /tmp/chushogi-az-usi-sampling-test tests/az_usi_sampling_test.cpp $(filter-out src/az/main.cpp src/az/usi_mode.cpp src/az/eval_client.cpp,$(AZSRC))
	/tmp/chushogi-az-usi-sampling-test
	$(PY) tests/az_usi_sampling_test.py

az-root-safety-test:
	$(CXX) $(CXXFLAGS) -o /tmp/chushogi-az-root-safety-test tests/az_root_safety_test.cpp $(filter-out src/az/main.cpp src/az/usi_mode.cpp src/az/eval_client.cpp,$(AZSRC))
	/tmp/chushogi-az-root-safety-test

az-usi-mate-guard-test: $(AZBIN)
	$(CXX) $(CXXFLAGS) -o /tmp/chushogi-az-usi-mate-guard-test tests/az_usi_mate_guard_test.cpp $(filter-out src/az/main.cpp src/az/usi_mode.cpp src/az/eval_client.cpp,$(AZSRC))
	/tmp/chushogi-az-usi-mate-guard-test
	$(PY) tests/az_usi_mate_guard_test.py

az-shallow-mate-test:
	$(CXX) $(CXXFLAGS) -o /tmp/chushogi-az-shallow-mate-test tests/az_shallow_mate_test.cpp $(filter-out src/az/main.cpp src/az/usi_mode.cpp src/az/eval_client.cpp,$(AZSRC))
	/tmp/chushogi-az-shallow-mate-test

az-start-history-test:
	$(CXX) $(CXXFLAGS) -o /tmp/chushogi-az-start-history-test tests/az_start_history_test.cpp $(filter-out src/az/main.cpp src/az/usi_mode.cpp src/az/eval_client.cpp,$(AZSRC))
	/tmp/chushogi-az-start-history-test

az-repetition-guard-test:
	$(CXX) $(CXXFLAGS) -o /tmp/chushogi-az-repetition-guard-test tests/az_repetition_guard_test.cpp $(filter-out src/az/main.cpp src/az/usi_mode.cpp src/az/eval_client.cpp,$(AZSRC))
	/tmp/chushogi-az-repetition-guard-test

az-test: $(BIN) $(AZBIN) az-search-value-test az-sampling-test az-usi-sampling-test az-usi-mate-guard-test az-shallow-mate-test az-root-safety-test az-start-history-test az-repetition-guard-test
	$(PY) tests/az_buffer_test.py
	$(PY) tests/az_tournament_test.py
	$(PY) tests/az_fork_test.py
	$(PY) tests/az_sampling_experiment_test.py
	$(PY) tests/az_simulation_budget_test.py
	$(PY) tests/az_value_target_experiment_test.py
	$(PY) tests/az_optimizers_test.py
	$(PY) tests/az_models_jcsa_test.py
	$(PY) tests/az_optimizer_experiment_test.py
	$(PY) tests/az_continue_training_test.py
	$(PY) tests/az_inference_batcher_test.py
	$(PY) tests/az_eval_output_test.py
	$(PY) tests/az_legal_policy_test.py
	$(PY) tests/az_selfplay_pool_test.py
	$(PY) tests/az_diversified_starts_test.py
	$(PY) tests/az_usi_repetition_test.py
	$(PY) tests/az_server_tuning_test.py
	$(PY) tests/az_boundary_resume_test.py
	$(PY) tests/az_encode_test.py $(GAMES1) $(GAMES2) --az ./$(AZBIN) --gen ./$(BIN)
	$(PY) tests/az_selfplay_test.py --az ./$(AZBIN) --gen ./$(BIN)
	$(PY) tests/az_mcts_test.py
	$(PY) tests/az_probe_test.py
	$(PY) tests/az_blunder_test.py
	$(PY) tests/az_root_audit_test.py
	$(PY) tests/az_safety_experiment_test.py
	$(PY) tests/az_safety_confirmation_test.py


# Regenerate the tracked test-case file from the downloaded game records.
# Explicit only: make test never rewrites it.
cases:
	python3 tests/make_cases.py tests/chushogi_cases.tsv $(GAMES1) $(GAMES2)

test: $(BIN)
	python3 tests/rule_test.py --binary ./$(BIN)
	python3 tests/jcsa_test.py --binary ./$(BIN)
	python3 tests/perft_test.py tests/perft_cases.tsv --binary ./$(BIN)
	python3 tests/status_test.py $(GAMES1) $(GAMES2) --binary ./$(BIN)
	python3 tests/mate_test.py $(GAMES1) $(GAMES2) --binary ./$(BIN)
	python3 tests/replay_test.py $(GAMES1) --binary ./$(BIN)
	python3 tests/replay_test.py $(GAMES2) --binary ./$(BIN)
	python3 tests/casefile_test.py tests/chushogi_cases.tsv --binary ./$(BIN)

# Play N random-versus-random games and write SFEN/USI records.
# Usage: make random-games GAMES=10 SEED=100
GAMES ?= 10
SEED ?= 1
random-games: $(BIN)
	python3 tools/random_match.py --games $(GAMES) --seed $(SEED) --binary ./$(BIN) --output random_games

clean:
	rm -f $(BIN) libchushogi.a $(LIBOBJ)

.PHONY: test clean random-games cases az-search-value-test az-sampling-test az-usi-sampling-test az-usi-mate-guard-test az-shallow-mate-test az-root-safety-test az-start-history-test az-repetition-guard-test
