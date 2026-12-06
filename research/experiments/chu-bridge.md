# Playing the 16-unit engine through chu-bridge

`chushogi-ab` speaks USI-Chu over standard input and output. The sibling `chu-server` project provides `chu-bridge`, which starts that engine, handles the CSA-style TCP session, sends complete move histories, translates the server clocks and forwards the engine's moves. This export uses lishogi rules. Choose a lishogi league. [USI-Chu specification](../../../chu-server/USI-CHU.md) · [Server session protocol](../../../chu-server/SERVER-PROTOCOL.md)

On this host the web dashboard at `http://panda97.local:8080/` listed the leagues `test`, `floodgate-60-1F` and `floodgate-600-10F`. The game TCP listener accepted a connection at `panda97.local:4081`. Addresses and league configuration refer to the installation inspected for this experiment.

## Play one live trial

From the chushogi checkout, replace `YOUR_PLAYER_NAME` with your intended tournament account. The server creates an account on first login.

```sh
./research/live_trial.py --name YOUR_PLAYER_NAME
```

The launcher verifies the frozen NNUE export and prompts for the password with input hidden. It waits in the unrated `test` league for a second player, accepts either side, prints moves and the server’s verdict, then logs out after one game. For unattended use it accepts `CHU_NAME` and `CHU_PASSWORD` from the environment. The current bridge takes the password as a process argument, visible to local users who can inspect its command line.

Use `./research/live_trial.py --check` for the offline engine check, or `--server HOST:PORT` to point the trial at another lishogi test server.

In a loopback trial with the tournament server and a fresh database, the referee accepted the engine’s first move, `11j11k`. The fixture opponent resigned, the launcher exited successfully, and the server recorded exactly one unrated game.

## Build and verify the bridge

These commands assume sibling checkouts and run from the chushogi directory. The server revision is `ec1fff43b04f1e0f98dc209b00f9362699671e5b`, with its rules submodule at `e749fdae951c12789d56935f2f8b34e06b7dcde9`.

```sh
make chushogi-ab
git -C ../chu-server submodule update --init
cargo build --locked --release --manifest-path ../chu-server/Cargo.toml -p chu-bridge -p chu-tools
bridge="$(realpath ../chu-server/target/release/chu-bridge)"
engine="$(realpath chushogi-ab)"
net="$(realpath research/models/az642-signed16.nnue)"
"$bridge" --conformance "$engine" --usi-option "EvalFile=$net" --usi-option QDepth=2 --usi-option Threads=1
```

To exercise the whole bridge session on loopback, run the scripted referee below after setting the three paths above. The fixture supplies its own temporary address and local credentials. It plays both colors, checks the clocks and legal moves, drops a connection midgame and requires the engine to resume and requeue.

```sh
export CHU_TEST_BRIDGE="$bridge" CHU_TEST_ENGINE="$engine" CHU_TEST_NET="$net"
../chu-server/target/release/chu-tools conformance --seed 642 --client \
  '"$CHU_TEST_BRIDGE" --engine "$CHU_TEST_ENGINE" --usi-option "EvalFile=$CHU_TEST_NET" --usi-option QDepth=2 --usi-option Threads=1 --server {server} --name nnue642_check --password offline-fixture --game test --games 3'
```

The frozen iteration 642 student passed all 10 engine checks, including request identifiers, interruption and 20 plies of legal self-play. It passed all 13 client checks across three scripted loopback games. The referee accepted all 11 client moves within their clocks, including after a disconnect. These tests used local fixture accounts. Live tournament participation is a separate action using the account and league below. [Engine transcript](../results/teacher-match642/bridge-usi.txt) · [Client transcript](../results/teacher-match642/bridge-csa.txt)

The floodgate leagues have Fischer clocks and use server pairing. For the direct student–teacher experiment, the local runner assigns both colors of each frozen opening, controls hardware for both players and verifies each result. [Head-to-head design](teacher-match642.md)
