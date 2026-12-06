// Collect played approaches and verify concrete one-ply defenses under the repository rules.
#include "status.h"
#include "usi_engine.h"
#include <algorithm>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

using namespace chu;

static std::vector<int> royals(const Position& p, Color side) {
  std::vector<int> out;
  for (int sq = 0; sq < kSquares; ++sq)
    if (p.at(sq) && colorOf(p.at(sq)) == side && isRoyal(roleOf(p.at(sq)))) out.push_back(sq);
  return out;
}

static int nearest(int sq, const std::vector<int>& targets) {
  int d = kFiles;
  for (int t : targets) d = std::min(d, dist(sq, t));
  return d;
}

static void scan(std::istringstream& in) {
  std::string seed, expected;
  std::getline(in, seed, '\t');
  std::getline(in, expected, '\t');
  Position p;
  if (!parseSfen(kStartSfen, p)) throw std::runtime_error("bad initial position");
  auto key = [](const std::string& s) { return s.substr(0, s.rfind(' ')); };
  std::unordered_map<std::string, int> counts{{key(kStartSfen), 1}};
  std::string ending = "playing", token;
  while (in >> token) {
    Move m;
    if (ending != "playing" || !parseUsiMove(token, m) || !isLegal(p, m))
      throw std::runtime_error("invalid trajectory at " + seed + " " + token);
    Position child = p;
    child.apply(m);
    std::string s = toSfen(child);
    int seen = ++counts[key(s)];
    auto board = evaluateStatus(child);
    if (board.end != GameEnd::Playing) {
      ending = gameEndName(board.end);
      if (board.winner >= 0) ending += std::string(" ") + colorName(static_cast<Color>(board.winner));
    } else if (seen >= 4) ending = "repetition";
    else if (child.moveNumber >= 1001) ending = "moveLimit";
    if (ending == "playing" && p.moveNumber > 10 && isLion(roleOf(p.at(m.from))) && m.from != m.to) {
      auto targets = royals(p, child.sideToMove);
      int from = nearest(m.from, targets), to = nearest(m.to, targets);
      if (to <= 2 && to < from && targets == royals(child, child.sideToMove))
        std::cout << seed << '\t' << p.moveNumber-1 << '\t' << token << '\t' << from << '\t' << to
                  << '\t' << targets.size() << '\t' << toSfen(p) << '\t' << s << '\n';
    }
    p = child;
  }
  if (ending != expected) throw std::runtime_error("wrong ending at " + seed);
}

// Require a continuing board with no legal, immediately winning board reply for the attacker.
static bool survivesReply(const Position& p) {
  if (evaluateStatus(p).end != GameEnd::Playing) return false;
  for (auto m : generateLegal(p)) {
    Position next = p;
    next.apply(m);
    if (evaluateStatus(next).winner == p.sideToMove) return false;
  }
  return true;
}

static void defenses(std::istringstream& in) {
  std::string sfen, square;
  std::getline(in, sfen, '\t');
  in >> square;
  Position p;
  int lion;
  if (!parseSfen(sfen, p) || !parseSquare(square, lion) || !p.at(lion) ||
      !isLion(roleOf(p.at(lion))) || colorOf(p.at(lion)) == p.sideToMove)
    throw std::runtime_error("invalid approaching lion");
  for (auto m : generateLegal(p)) {
    Position next = p;
    next.apply(m);
    bool capture = next.at(lion) != p.at(lion);
    bool escape = isRoyal(roleOf(p.at(m.from))) && dist(m.from, lion) <= 2 && dist(m.to, lion) > 2;
    if (escape && !capture) {
      for (int sq = 0; sq < kSquares; ++sq)
        if (next.at(sq) && colorOf(next.at(sq)) == next.sideToMove &&
            isLion(roleOf(next.at(sq))) && dist(m.to, sq) <= 2) escape = false;
    }
    if ((capture || escape) && survivesReply(next))
      std::cout << (capture ? "capture:" : "escape:") << moveToUsi(m) << ' ';
  }
  std::cout << '\n' << std::flush;
}

// Generate a reachable two-royal scenario from a supplied random opening.
static void guide(std::istringstream& in) {
  unsigned seed;
  in >> seed;
  std::mt19937 rng(seed);
  const Color defender = static_cast<Color>(seed % 2);
  Position p;
  parseSfen(kStartSfen, p);
  std::vector<std::string> moves;
  std::unordered_map<std::string, int> occurrences;
  auto record = [&](const Position& position) {
    std::string s = toSfen(position);
    return ++occurrences[s.substr(0, s.rfind(' '))];
  };
  record(p);
  std::string token;
  while (in >> token) {
    Move m;
    if (!parseUsiMove(token, m) || !isLegal(p, m)) throw std::runtime_error("illegal guided opening");
    p.apply(m);
    moves.push_back(token);
    if (record(p) >= 4 || evaluateStatus(p).end != GameEnd::Playing)
      throw std::runtime_error("terminal guided opening");
  }
  while (moves.size() < 120) {
    int elephant = kNoSquare;
    std::vector<int> lions;
    for (int sq = 0; sq < kSquares; ++sq) {
      if (p.at(sq) == makePiece(Elephant, defender)) elephant = sq;
      if (p.at(sq) && isLion(roleOf(p.at(sq))) && colorOf(p.at(sq)) != defender) lions.push_back(sq);
    }
    const auto targets = royals(p, defender);
    bool dual = targets.size() > 1;
    if (lions.empty() || (!dual && elephant == kNoSquare)) return;
    Move best;
    int bestScore = -10000;
    bool finish = false;
    for (auto m : generateLegal(p)) {
      auto protectedPiece = [&](int sq) {
        if (sq == kNoSquare || sq == m.from || !p.at(sq)) return false;
        Role r = roleOf(p.at(sq));
        return isRoyal(r) || isLion(r) || r == Elephant;
      };
      if (protectedPiece(m.mid) || protectedPiece(m.to)) continue;
      int score = int(rng() % 64);
      bool approach = false;
      if (!dual && p.sideToMove == defender) {
        int step = defender == Sente ? -1 : 1;
        if (m.from == elephant) {
          score += 39 + 60 * step * (sqY(m.to) - sqY(m.from));
          if (m.promote) score += 1000;
        } else if (std::abs(sqX(m.from) - sqX(elephant)) <= 1 &&
                   sqY(m.from) == sqY(elephant) + step) score += 60;
      }
      if (p.sideToMove != defender && isLion(roleOf(p.at(m.from)))) {
        if (dual) {
          int oldDist = nearest(m.from, targets), newDist = nearest(m.to, targets);
          score += 24 * (oldDist - newDist);
          approach = newDist <= 2 && oldDist > newDist;
          if (approach) score += 1000;
        } else {
          score += 12 * (std::abs(dist(m.from, elephant)-4) - std::abs(dist(m.to, elephant)-4));
        }
      }
      if (score > bestScore) { bestScore = score; best = m; finish = approach; }
    }
    if (best.from == kNoSquare) return;
    Position next = p;
    next.apply(best);
    if (record(next) >= 4 || evaluateStatus(next).end != GameEnd::Playing) return;
    moves.push_back(moveToUsi(best));
    if (finish) {
      std::cout << seed << '\t' << moves.size()-1 << '\t' << moves.back() << '\t'
                << nearest(best.from, targets) << '\t' << nearest(best.to, targets) << '\t'
                << targets.size() << '\t' << toSfen(p) << '\t' << toSfen(next) << '\t';
      for (const auto& move : moves) std::cout << move << ' ';
      std::cout << '\n';
      return;
    }
    p = next;
  }
}

int main(int argc, char** argv) try {
  if (argc != 2) throw std::runtime_error("usage: lion-encounters scan|defenses|guide");
  std::string mode = argv[1], line;
  if (mode != "scan" && mode != "defenses" && mode != "guide") throw std::runtime_error("unknown mode");
  while (std::getline(std::cin, line)) {
    std::istringstream in(line);
    if (mode == "scan") scan(in);
    else if (mode == "defenses") defenses(in);
    else guide(in);
  }
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
