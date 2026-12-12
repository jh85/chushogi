#include "status.h"

#include "attacks.h"
#include "movegen.h"

namespace chu {

namespace {

// Dead pieces are pawns and lances already stuck on the last rank: they can
// never move again and count for neither side in the baring/material rules.
bool isDead(Role r, int sq, Color c) {
  return (r == Pawn || r == Lance) && sqY(sq) == backrankY(c);
}

// R-E4 (delta row 4): how many counting pieces, royal included, bare a lone
// royal. lishogi: two or more. JCSA regulates only "two kings and one piece"
// (R-E4, R-E5): exactly two, and against more pieces play continues. With
// two pieces the adjacency exception in bareKing is R-E6a: a piece the lone
// royal can recapture at once does not win.
template <RuleSet R>
bool baresLoneRoyal(int theirPieces) {
  if constexpr (R == RuleSet::JCSA)
    return theirPieces == 2;
  else
    return theirPieces > 1;
}

// Chushogi.bareKing: was `color`'s king bared?
template <RuleSet R>
bool bareKing(const Position& pos, Color color) {
  int ourPieces = 0, ourRoyals = 0, ourRoyalSq = kNoSquare;
  int theirPieces = 0, theirRoyals = 0;
  bool adjacentThreat = false;
  int theirCounting[kSquares];
  int nTheirCounting = 0;

  for (int s = 0; s < kSquares; ++s) {
    const uint8_t p = pos.board[s];
    if (!p) continue;
    const Role r = roleOf(p);
    if (colorOf(p) == color) {
      if (!isDead(r, s, colorOf(p))) ++ourPieces;
      if (isRoyal(r)) {
        ++ourRoyals;
        ourRoyalSq = s;
      }
    } else {
      // For the winning side, pawns and go-betweens do not count (they must
      // first promote safely), and dead pieces count for nobody.
      const bool counts = r != Pawn && r != GoBetween &&
                          !isDead(r, s, colorOf(p));
      if (counts) {
        ++theirPieces;
        theirCounting[nTheirCounting++] = s;
      }
      if (isRoyal(r)) ++theirRoyals;
    }
  }
  // The adjacency test must not depend on the scan order: our royal may be
  // found after some of their counting pieces.
  if (ourRoyalSq != kNoSquare)
    for (int i = 0; i < nTheirCounting; ++i)
      if (dist(ourRoyalSq, theirCounting[i]) == 1) adjacentThreat = true;

  return ourPieces == 1 &&    // we have only a single (non-dead) piece
         ourRoyals == 1 &&    // and that piece is royal
         baresLoneRoyal<R>(theirPieces) &&  // opponent has enough to bare it
         theirRoyals >= 1 &&  // but they have at least one royal
         !inCheck(pos, !color) &&  // no threat of immediate royal capture
         (theirPieces > 2 || !adjacentThreat);
  // opponent either has more pieces than we can capture back, or our lone
  // royal does not stand next to (threaten to bare) any of their pieces
}

// Chushogi.isInsufficientMaterial: only two non-dead pieces left, both royal,
// and neither side is in check.
bool insufficientMaterial(const Position& pos) {
  int live = 0, royalsSente = 0, royalsGote = 0;
  for (int s = 0; s < kSquares; ++s) {
    const uint8_t p = pos.board[s];
    if (!p) continue;
    const Role r = roleOf(p);
    if (!isDead(r, s, colorOf(p))) ++live;
    if (isRoyal(r)) (colorOf(p) == Sente ? royalsSente : royalsGote)++;
  }
  return live == 2 && royalsSente == 1 && royalsGote == 1 &&
         !inCheck(pos, Sente) && !inCheck(pos, Gote);
}

int royalCount(const Position& pos, Color color) {
  int n = 0;
  for (int s = 0; s < kSquares; ++s) {
    const uint8_t p = pos.board[s];
    if (p && colorOf(p) == color && isRoyal(roleOf(p))) ++n;
  }
  return n;
}

// Collects up to two royal squares of `color` and returns the total count.
int findRoyals(const Position& pos, Color color, int& r0, int& r1) {
  int n = 0;
  r0 = r1 = kNoSquare;
  for (int s = 0; s < kSquares; ++s) {
    const uint8_t p = pos.board[s];
    if (p && colorOf(p) == color && isRoyal(roleOf(p))) {
      if (n == 0) r0 = s;
      else if (n == 1) r1 = s;
      ++n;
    }
  }
  return n;
}

// Can `!side` legally capture both of `side`'s royals (on `r0` and `r1`) in a
// single double move? Only lion-power pieces (Lion, Promoted Kirin, Horned
// Falcon, Soaring Eagle) can capture two pieces in one move, and lion-trading
// / sakishishi restrictions never ban capturing a royal.
bool canCaptureBothRoyals(const Position& pos, Color side, int r0, int r1) {
  if (dist(r0, r1) != 1) return false;
  const Color by = !side;
  const Dir u = physical(kU, by);
  const Dir ul = physical(kUL, by);
  const Dir ur = physical(kUR, by);

  auto checkOrder = [&](int ms, int d) -> bool {
    const int mx = sqX(ms), my = sqY(ms);
    // Lion / Promoted Kirin: any square adjacent to `ms` can step ms -> d
    // (since dist(ms, d) == 1 implies dist(s, d) <= 2, and s != d because d
    // holds `side`'s royal).
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
        if (dx == 0 && dy == 0) continue;
        const int sx = mx + dx, sy = my + dy;
        if (!onBoard(sx, sy)) continue;
        const uint8_t p = pos.board[makeSq(sx, sy)];
        if (p && colorOf(p) == by && isLion(roleOf(p))) return true;
      }
    }
    // Horned Falcon (forward 2-step) and Soaring Eagle (forward-diagonal
    // 2-step): origin `s` must be colinear behind `ms` along a lion-power
    // direction of `by`.
    const int dx = sqX(d) - mx, dy = sqY(d) - my;
    const int sx = mx - dx, sy = my - dy;
    if (!onBoard(sx, sy)) return false;
    const uint8_t p = pos.board[makeSq(sx, sy)];
    if (!p || colorOf(p) != by) return false;
    const Role role = roleOf(p);
    if (role == Falcon && dx == u.dx && dy == u.dy) return true;
    if (role == Eagle &&
        ((dx == ul.dx && dy == ul.dy) || (dx == ur.dx && dy == ur.dy)))
      return true;
    return false;
  };

  return checkOrder(r0, r1) || checkOrder(r1, r0);
}

// Can `!side` capture ALL of `side`'s remaining royals in a single move?
// (One royal: it is attacked; two royals: a double-move piece threatens both;
// three or more royals: impossible in one move.)
bool allRoyalsThreatened(const Position& pos, Color side) {
  int r0, r1;
  const int n = findRoyals(pos, side, r0, r1);
  if (n == 1)
    return threatened(pos, !side, r0, /*pawnsOnly=*/false, kNoSquare,
                      kNoSquare);
  if (n == 2) return canCaptureBothRoyals(pos, side, r0, r1);
  return false;
}

template <RuleSet R>
StatusResult evaluate(const Position& pos, const bool* hasLegalMoves = nullptr) {
  // Same order as scalashogi Chushogi.status (minus repetition). Under JCSA,
  // the baring threshold differs (R-E4) and checkmate ends the game (R-E1):
  // when the side to move's remaining royal(s) are all threatened with capture
  // in one move and no legal move escapes (neither removing the threat,
  // promoting to a second royal that survives, nor capturing all of the
  // opponent's royals).
  if (royalCount(pos, pos.sideToMove) == 0)
    return {GameEnd::RoyalsLost, !pos.sideToMove};
  const bool bareSente = bareKing<R>(pos, Sente);
  const bool bareGote = bareKing<R>(pos, Gote);
  if (bareSente || bareGote)
    return {GameEnd::BareKing, bareSente ? Gote : Sente};
  if constexpr (R == RuleSet::JCSA) {
    const Color us = pos.sideToMove;
    const Color them = !us;
    const bool threatenedNow = allRoyalsThreatened(pos, us);
    if (hasLegalMoves && !*hasLegalMoves)
      return {threatenedNow ? GameEnd::Checkmate : GameEnd::Stalemate, them};
    if (!threatenedNow) {
      if (!hasLegalMoves && generateLegal(pos).empty())
        return {GameEnd::Stalemate, them};
      if (insufficientMaterial(pos)) return {GameEnd::Draw, -1};
      return {GameEnd::Playing, -1};
    }
    const std::vector<Move> legal = generateLegal(pos);
    if (legal.empty()) return {GameEnd::Checkmate, them};
    const int oppRoyals = royalCount(pos, them);
    Position work = pos;
    for (const Move& m : legal) {
      const MoveUndo undo(work, m);
      work.apply(m);
      const bool capturedAllOpp =
          oppRoyals > 0 && royalCount(work, them) == 0;
      const bool escaped = capturedAllOpp || !allRoyalsThreatened(work, us);
      undo.restore(work);
      if (escaped) return {GameEnd::Playing, -1};
    }
    return {GameEnd::Checkmate, them};
  }
  if (hasLegalMoves ? !*hasLegalMoves : generateLegal(pos).empty())
    return {GameEnd::Stalemate, !pos.sideToMove};
  if (insufficientMaterial(pos)) return {GameEnd::Draw, -1};
  return {GameEnd::Playing, -1};
}

}  // namespace

StatusResult evaluateStatus(const Position& pos) {
  return pos.rules == RuleSet::JCSA ? evaluate<RuleSet::JCSA>(pos)
                                    : evaluate<RuleSet::Lishogi>(pos);
}

StatusResult evaluateStatus(const Position& pos, bool hasLegalMoves) {
  return pos.rules == RuleSet::JCSA ? evaluate<RuleSet::JCSA>(pos, &hasLegalMoves)
                                    : evaluate<RuleSet::Lishogi>(pos, &hasLegalMoves);
}

const char* gameEndName(GameEnd end) {
  switch (end) {
    case GameEnd::Playing: return "playing";
    case GameEnd::RoyalsLost: return "royalslost";
    case GameEnd::BareKing: return "bareking";
    case GameEnd::Stalemate: return "stalemate";
    case GameEnd::Draw: return "draw";
    case GameEnd::Checkmate: return "checkmate";
  }
  return "?";
}

const char* colorName(int color) {
  return color == Sente ? "sente" : color == Gote ? "gote" : "-";
}

}  // namespace chu
