// Replay a complete history and ask the existing all-legal-move solver about the attacker.
#include "ab/solve.h"
#include "usi_engine.h"

#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace chu;
using namespace chu::ab;

int main(int argc, char** argv) try {
  if (argc != 3) throw std::runtime_error("usage: defense-proof DEPTH NODES");
  const int depth = std::stoi(argv[1]);
  const int64_t budget = std::stoll(argv[2]);
  if (depth < 1 || depth > 32 || budget < 1) throw std::runtime_error("invalid scope");
  for (std::string line; std::getline(std::cin, line);) {
    std::istringstream in(line);
    std::string expected, token;
    std::getline(in, expected, '\t');
    Position initial;
    if (!parseSfen(kStartSfen, initial)) throw std::runtime_error("invalid initial position");
    State state(initial);
    while (in >> token) {
      Move m;
      if (!parseUsiMove(token, m) || !isLegal(state.pos, m)) throw std::runtime_error("illegal history");
      state.make(m);
    }
    if (toSfen(state.pos) != expected || state.drawnByHistory()) throw std::runtime_error("wrong child");
    const Color attacker = state.pos.sideToMove;
    int64_t remaining = budget;
    Proof result = solve(state, attacker, depth, remaining);
    std::string best = "-";
    if (result == Proof::Yes) {
      int64_t witnessBudget = budget;
      for (auto m : generateLegal(state.pos)) {
        auto undo = state.make(m);
        auto child = solve(state, attacker, depth - 1, witnessBudget);
        state.undo(undo);
        if (child == Proof::Yes) { best = moveToUsi(m); break; }
      }
      if (best == "-") throw std::runtime_error("missing winning move");
    }
    std::cout << (result == Proof::Yes ? "win" : result == Proof::Unknown ? "unknown" : "no-within-depth")
              << '\t' << budget - remaining << '\t' << best << '\n';
  }
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
