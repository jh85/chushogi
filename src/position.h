// Internal position representation for Chu Shogi, and move application.

#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "types.h"

namespace chu {

// The rules a position is played under: lishogi's (the default) or the Japan
// Chu Shogi Association's over-the-board rules, as specified in docs/jcsa/.
enum class RuleSet : uint8_t { Lishogi, JCSA };

struct Position {
  std::array<uint8_t, kSquares> board{};  // piece ids, 0 = empty
  Color sideToMove = Sente;
  // Chu shogi lion-trading state: if the immediately preceding move captured
  // a lion with a non-lion piece, this holds the square where that lion was
  // taken; otherwise kNoSquare. (Serialized in the third SFEN field.)
  int16_t lastLionCapture = kNoSquare;
  int moveNumber = 1;
  // Rule set used by the move generator and the game-end status. Not part of
  // the SFEN.
  RuleSet rules = RuleSet::Lishogi;

  uint8_t at(int sq) const { return board[sq]; }
  bool empty(int sq) const { return board[sq] == 0; }

  // Applies a move (assumed legal, e.g. one of generateLegal()'s results).
  // Mirrors scalashogi Situation.move + finalizeAfterUsi.
  void apply(const Move& m);

  // Side-to-move canonicalization: mirrored board + swapped colors, so the
  // side to move is always viewed as sente (see flipSquare below).
  Position flipped() const;
};

// A move changes at most three squares, including lion igui (from == to).
// Save distinct squares so double captures and returns restore exactly.
struct MoveUndo {
  std::array<int16_t, 3> squares{};
  std::array<uint8_t, 3> pieces{};
  int count = 0;
  int16_t lastLionCapture;
  int moveNumber;
  Color sideToMove;

  MoveUndo(const Position& pos, const Move& move)
      : lastLionCapture(pos.lastLionCapture), moveNumber(pos.moveNumber),
        sideToMove(pos.sideToMove) {
    for (int sq : {int(move.from), int(move.mid), int(move.to)}) {
      if (sq == kNoSquare) continue;
      bool duplicate = false;
      for (int i = 0; i < count; ++i) duplicate |= squares[i] == sq;
      if (!duplicate) {
        squares[count] = sq;
        pieces[count++] = pos.board[sq];
      }
    }
  }
  void restore(Position& pos) const {
    for (int i = 0; i < count; ++i) pos.board[squares[i]] = pieces[i];
    pos.lastLionCapture = lastLionCapture;
    pos.moveNumber = moveNumber;
    pos.sideToMove = sideToMove;
  }
};

// Promotion-zone helpers (Chushogi.promotionRanks / backrank).
inline bool inPromotionZone(int sq, Color c) {
  int y = sqY(sq);
  return c == Sente ? y <= 3 : y >= 8;
}
inline int backrankY(Color c) { return c == Sente ? 0 : kRanks - 1; }

// Promotion by the zone, the same under every rule set (R-P1, R-P2): entering
// the zone from outside, or making a capture while starting or landing in it.
inline bool zonePromotion(Color c, int from, int to, bool capture) {
  bool destIn = inPromotionZone(to, c);
  bool origIn = inPromotionZone(from, c);
  if (destIn && !origIn) return true;
  if (capture && (destIn || origIn)) return true;
  return false;
}

// Chushogi.canPromote: zonePromotion, or the last-rank exception (pawn and
// lance under lishogi; pawn only under JCSA, R-P3/R-P4).
inline bool canPromote(Role role, Color c, int from, int to, bool capture,
                       RuleSet rules = RuleSet::Lishogi) {
  if (promoteRole(role) < 0) return false;
  if (zonePromotion(c, from, to, capture)) return true;
  const bool backrankExempt =
      rules == RuleSet::JCSA ? role == Pawn : (role == Pawn || role == Lance);
  return backrankExempt && sqY(to) == backrankY(c);
}

// ---- Side-to-move canonicalization (AlphaZero input convention) ----
// Mirror the board across the horizontal axis and swap colors, so the side
// to move is always encoded as sente (JHBR3's board.Flipped() equivalent).
inline int flipSquare(int sq) {
  return (kRanks - 1 - sqY(sq)) * kFiles + sqX(sq);
}
inline uint8_t flipPiece(uint8_t p) { return p ? ((p - 1) ^ 1) + 1 : 0; }
inline Move flipMove(const Move& m) {
  Move r = m;
  r.from = flipSquare(m.from);
  r.to = flipSquare(m.to);
  if (m.mid != kNoSquare) r.mid = flipSquare(m.mid);
  return r;
}
// Same transform on the move as a USI string (e.g. "6c6d" -> "6j6i").
std::string flipUsiMove(const std::string& token);

}  // namespace chu
