#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include "../src/az/selfplay.h"
#include "../src/movegen.h"
#include "../src/sfen.h"
#include "../src/usi.h"

void check(bool good, const char* message) {
  if (!good) throw std::runtime_error(message);
}

int main() {
  const std::string initial =
    "lfcsgekgscfl/a1b1txot1b1a/mvrhdqndhrvm/pppppppppppp/3i4i3/12/12/"
    "3I4I3/PPPPPPPPPPPP/MVRHDNQDHRVM/A1B1TOXT1B1A/LFCSGKEGSCFL b - 1";
  chu::Position pos;
  check(chu::parseSfen(initial,pos),"initial SFEN");
  std::vector<std::string> prefix;
  for (int i=0;i<3;++i) {
    auto move=chu::generateLegal(pos).front();
    prefix.push_back(chu::moveToUsi(move));pos.apply(move);
  }
  az::RandomEval eval;
  az::SelfplayConfig cfg;cfg.mcts.sims=16;cfg.mcts.batchSize=4;
  cfg.mcts.rootNoise=false;cfg.mcts.maxPlyCap=6;
  auto rec=az::playGame(initial,cfg,eval,prefix);
  check(rec.startPly==3 && rec.moves.size()==6 && rec.samples.size()==3,
        "prefix is retained, not retrained or counted as new positions");
  check(std::equal(prefix.begin(),prefix.end(),rec.moves.begin()),"unchanged history");
  for (size_t i=0;i<rec.samples.size();++i) {
    check(rec.samples[i].ply==static_cast<int>(i)+3,"absolute sample ply");
    check(std::abs(rec.samples[i].progress-(i+3)/1000.f)<1e-6,"absolute progress");
  }
  check(rec.reason=="plycap","prefix consumes original draw cap");
  bool rejected=false;
  try {az::playGame(initial,cfg,eval,{"1a1l"});}
  catch(const std::invalid_argument&) {rejected=true;}
  check(rejected,"illegal prefix rejected");

  const std::string repetitionInitial =
    "k11/12/12/12/12/5n6/5N6/12/12/12/12/11K b - 1";
  check(chu::parseSfen(repetitionInitial,pos),"repetition SFEN");
  prefix.clear();
  for (int i=0;i<6;++i) {
    auto legal=chu::generateLegal(pos);
    auto pass=std::find_if(legal.begin(),legal.end(),[&](const chu::Move& m){
      return m.from==m.to && m.mid!=chu::kNoSquare && pos.empty(m.mid);
    });
    check(pass!=legal.end(),"lion pass exists");
    prefix.push_back(chu::moveToUsi(*pass));pos.apply(*pass);
  }
  cfg.mcts.maxPlyCap=1000;
  rec=az::playGame(repetitionInitial,cfg,eval,prefix);
  check(rec.reason=="fourfold" && rec.samples.empty(),"history retains fourfold repetition");
  prefix.pop_back();
  // Stop after the first continued position so its independently known
  // repetition plane can be inspected regardless of which move is sampled.
  cfg.mcts.maxPlyCap=6;
  rec=az::playGame(repetitionInitial,cfg,eval,prefix);
  check(rec.samples.size()==1 && rec.samples[0].ply==5,"continued repetition sample");
  const auto& bits=rec.samples[0].packedPlanes;
  for (int square=0;square<az::kBoard;++square) {
    const int bit=80*az::kBoard+square;
    check((bits[bit/8]>>(7-bit%8))&1,"prior repetition encoded after continuation");
  }
  std::cout<<"start history: legality, samples, absolute progress, cap and repetition passed\n";
}
