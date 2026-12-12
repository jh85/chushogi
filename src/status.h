// Game-end status evaluation, ported from scalashogi's Chushogi.status:
//   RoyalsLost  - side to move has no royal piece left
//   BareKing    - one side was reduced to a lone royal under the baring rule
//   Stalemate   - side to move has no legal moves (loses)
//   Draw        - insufficient material (only two royals, no checks)
//   Checkmate   - under RuleSet::JCSA, the side to move's royal(s) are under
//                 immediate capture threat and no legal move escapes (R-E1)
// Repetition/perpetual-check outcomes are history-dependent and therefore
// out of scope (they cannot be computed from a single position).
// Under RuleSet::JCSA (Position::rules) the baring rule needs exactly one
// counting piece besides the royal (R-E4) and checkmate ends the game (R-E1);
// the other outcomes are the same.

#pragma once

#include "position.h"

namespace chu {

enum class GameEnd { Playing, RoyalsLost, BareKing, Stalemate, Draw, Checkmate };

struct StatusResult {
  GameEnd end = GameEnd::Playing;
  int winner = -1;  // Sente(0) / Gote(1), or -1 for draws and ongoing games
};

// Game-end status of the position under pos.rules.
StatusResult evaluateStatus(const Position& pos);

// Same adjudication when the caller already knows whether any legal move
// exists. Avoids generating the same moves twice inside a search node.
StatusResult evaluateStatus(const Position& pos, bool hasLegalMoves);

const char* gameEndName(GameEnd end);
const char* colorName(int color);

}  // namespace chu
